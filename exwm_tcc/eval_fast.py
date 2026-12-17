"""Evaluate paired LIBERO validation roots and probe joint checkpoint continuation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import atomic_write_json, sha256_file
from .cache import cached_batch
from .dataset import LiberoDataset
from .train_fast import (
    MODES, CompileTrial, TaskTable, _adamw, _cached_predictor, _check_world_blob,
    _configure_precision, _draw, _install_head, _joint_terms, _json_digest, _load,
    _make_joint, _manifest, _neural_amp, _restore_rng, _rng_state, _root_bank,
    _set_center, _update, _world, _world_state,
)


def _heads(entries):
    heads = {}
    for item in entries:
        mode, sep, path = item.partition("=")
        if not sep or not path or mode not in MODES or mode in heads:
            raise ValueError(f"expected one MODE=PATH per arm, got {item!r}")
        heads[mode] = path
    if set(heads) != set(MODES):
        raise ValueError("evaluation requires M00, M10, M01 and M11 checkpoints")
    return heads


def _check_head(ds, blob, words, dyn_sha, dyn_state, root_cache_sha=None):
    _check_world_blob(ds, blob)
    meta = blob["meta"]
    if meta.get("dynamics_sha256") not in (None, dyn_sha):
        raise ValueError("joint checkpoint uses a different dynamics model")
    if root_cache_sha is not None and meta.get("root_cache_sha256") != root_cache_sha:
        raise ValueError("joint checkpoint root_cache_sha256 missing or mismatched")
    if meta.get("text_sha256") not in (None, words.sha256):
        raise ValueError("joint checkpoint uses a different instruction table")
    if meta.get("lag", 2) != 2 or meta.get("split", "train") != "train":
        raise ValueError("evaluation expects train-fold heads with lag=2")
    for name, tensor in dyn_state.items():
        if name.startswith("predictor.") and name != "predictor.tokens.center_m":
            head_key = "physics." + name.removeprefix("predictor.")
            if head_key not in blob["state"] or not torch.equal(tensor, blob["state"][head_key]):
                raise ValueError(f"head changed frozen dynamics tensor: {head_key}")


def _load_heads(paths, ds, device, words, world, dynamics_path, dynamics_blob, root_cache_sha=None):
    heads, info = {}, {}
    digest = sha256_file(dynamics_path)
    dyn_state = _world_state(dynamics_blob)
    paired = None
    for mode, path in paths.items():
        blob = _load(path)
        _check_head(ds, blob, words, digest, dyn_state, root_cache_sha)
        match = ({k: v for k, v in blob["config"].items() if k != "mode"},
                 blob["step"], blob["meta"], blob["state"]["arm_center"].tolist(),
                 blob["state"]["arm_scale"].tolist())
        if paired is not None and match != paired:
            raise ValueError("the four heads differ in training plan, step, scale or config")
        paired = match
        net = _make_joint(world, ds, device, mode, words, blob["meta"]["seed"])
        _install_head(net, blob)
        _set_center(net.physics, ds)
        heads[mode] = net.eval().requires_grad_(False)
        info[mode] = {"checkpoint": str(path), "sha256": sha256_file(path), "step": blob["step"]}
    return heads, info


def _insert_unique(dst, src):
    if not dst.keys().isdisjoint(src):
        raise ValueError("repeated evaluation root")
    dst.update(src)


def _libero_physical(world, records, teachers):
    """The native physical metrics, reducing only over present bodies in LIBERO."""
    from exwm_core.model.predictor_v9 import Run
    from exwm_joint.loss import signed_targets

    h = world.H
    for j, keys in enumerate(records.keys, 1):
        world.rollout.check_keys(j, keys)
    y = signed_targets(world.root, records, Run.GC0)
    pos = y.boundary.position
    p = pos.values[0, 0, :, :16]
    valid = pos.valid[0, 0, :, :16].all(-1).all(0)
    z = torch.stack([s.physical.origin_ref[0, :16] for s in world.rollout.states])

    def mm(value):
        return float(value[..., valid, :].norm(dim=-1).mean() * 1000) if valid.any() else None

    actual = p[1:] - p[:1]
    drift = z[1:] - z[:1]
    vel = world.root.state.velocity_ref[0, :16]
    time = torch.arange(1, h + 1, device=z.device)[:, None, None] * .05
    teacher = teachers[h]
    if teacher.keys != records.keys[-1]:
        raise ValueError("visual endpoint mismatch")
    event = y.events.global_events
    score = torch.stack([c.global_events.sigmoid()[0] for c in world.events])
    contact = (score - event.values[0, 0].float()).square()[event.valid[0, 0]]
    return {
        "h0_mm": mm(z[0] - p[0]), "fde_mm": mm(z[-1] - p[-1]),
        "copy_fde_mm": mm(z[0] - p[-1]), "delta_ade_mm": mm(drift - actual),
        "zero_ade_mm": mm(actual), "constant_velocity_ade_mm": mm(time * vel - actual),
        "visual_mse": float((world.latent(h)[:, 0, :8] - teacher.values).square().mean()),
        "copy_visual_mse": float((world.latent(0)[:, 0, :8] - teacher.values).square().mean()),
        "event_brier": float(contact.mean()) if contact.numel() else None,
    }


@torch.no_grad()
def evaluate(a, ds, device, world, bank, words, heads):
    from exwm_joint.code import World
    from exwm_joint.compare import measure, summarize
    from exwm_joint.evaluate import average, physical_metrics
    from tools import frozen_query

    result = {
        "split": ds.split, "lag": ds.lag, "per_parent": a.per_parent,
        "selection_seed": a.seed, "roots": {}, "physical": {}, "policy": {},
        "frozen_query": {}, "workspace_center": ds.center.tolist(),
    }
    for h in (2, 8):
        groups = ds.groups[h]
        if not groups:
            raise ValueError(f"no H{h} roots on the {ds.split} fold")
        rng = np.random.default_rng(a.seed)
        selected = np.concatenate([rng.permutation(group)[:a.per_parent or len(group)]
                                   for group in groups])
        actual = {}
        scores = {mode: {} for mode in MODES}
        frozen = {mode: {} for mode in ("M10", "M11")}
        for row in selected:
            rows = np.array([row], dtype=np.int64)
            root, past, records, future = cached_batch(bank, ds, h, rows)
            lang = words.gather(ds, rows)
            roll = World.from_rollout(world.predictor(root, records.query, emit_code=True))
            k = records.observed[0]
            try:
                phys = physical_metrics(roll, records, future)
            except ValueError as exc:
                if str(exc) != "missing D293 objects":
                    raise
                phys = _libero_physical(roll, records, future)
            if not records.events.global_events.valid.any():
                phys["event_brier"] = None
            if any(v is not None and not math.isfinite(v) for v in phys.values()):
                raise FloatingPointError(f"nonfinite physical metric for {k.root} (H{h})")
            _insert_unique(actual, {(k.parent, k.root): phys})
            for mode, net in heads.items():
                _insert_unique(scores[mode], measure(net.generate(root, lang, past), records))
                if mode in frozen:
                    _insert_unique(frozen[mode], frozen_query.score(net, root, past, lang, records))
        result["roots"][h] = {"windows": len(actual), "parents": len(groups)}
        result["physical"][h] = average(actual)
        result["policy"][h] = summarize(scores, seed=a.seed)
        result["frozen_query"][h] = {mode: frozen_query.summarize(rows) for mode, rows in frozen.items()}
    return result


def _optimizer_step(opt):
    steps = [int(row["step"].item()) for row in opt.state.values() if "step" in row]
    if not steps:
        raise ValueError("checkpoint has no optimizer step counters")
    return max(steps)


def _compare_state(a, b):
    if a.keys() != b.keys():
        raise ValueError("checkpoint tensor keys differ")
    errors = []
    for k, x in a.items():
        y = b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"checkpoint tensor metadata differs: {k}")
        if x.is_floating_point():
            errors.append((x.float() - y.float()).abs().max().item())
        elif not torch.equal(x, y):
            raise ValueError(f"checkpoint tensor differs: {k}")
    return max(errors, default=0.0)


def _compare_optimizer(a, b):
    if a["param_groups"] != b["param_groups"] or a["state"].keys() != b["state"].keys():
        raise ValueError("optimizer parameter groups or slots differ")
    return max((_compare_state(x, b["state"][i]) for i, x in a["state"].items()), default=0.0)


def check_resume(a, device, bank, words, dynamics_blob, checkpoint):
    """Continue from disk and from a round-tripped live boundary on identical rows.

    An optional next-step reference verifies continuity against a separately
    recorded trajectory, rather than replay repeatability alone.
    """
    saved = _load(checkpoint, require_sha=True)
    meta = saved["meta"]
    ds = LiberoDataset(a.dataset, split=meta["split"], lag=meta["lag"], verify_sha=False)
    dyn_sha = sha256_file(a.dynamics)
    _check_head(ds, saved, words, dyn_sha, _world_state(dynamics_blob))
    use_bank = bank if meta["root_cache_sha256"] else None
    if use_bank is not None and meta["root_cache_sha256"] != bank.manifest["roots_sha256"]:
        raise ValueError("resume check requires the root cache used by the checkpoint")
    step = saved["step"]
    if not 0 < step < meta["steps"]:
        raise ValueError("choose a checkpoint with a following step in its original --steps plan")
    path = a.batch_manifest or saved.get("batch_manifest")
    if a.batch_manifest and not Path(a.batch_manifest).is_file():
        raise ValueError("--batch-manifest does not exist")
    manifest = _manifest(ds, path if path and Path(path).is_file() else None,
                         meta["seed"], meta["steps"], meta["batch_size"])
    if _json_digest(manifest) != meta["batch_manifest_sha256"]:
        raise ValueError("resume batch manifest hash mismatch; provide the original --batch-manifest")
    h, rows = _draw(manifest, step)
    _configure_precision(meta["precision"])

    def restore(blob):
        world = (_cached_predictor(ds, device, a.dynamics, dynamics_blob) if use_bank is not None
                 else _world(ds, device, blob=dynamics_blob))
        net = _make_joint(world, ds, device, blob["config"]["mode"], words, meta["seed"])
        _install_head(net, blob)
        _set_center(net.physics, ds)
        params = [p for p in net.parameters() if p.requires_grad]
        opt = _adamw(params, meta["fused_adamw"])
        opt.load_state_dict(blob["optimizer"])
        if _optimizer_step(opt) != step:
            raise ValueError("optimizer counters do not agree with the checkpoint step")
        _restore_rng(blob)
        return world, net, params, opt

    def advance(world, net, params, opt):
        amp = (net.blocks, net.text, net.to_z, net.time, net.action_embed, net.read, net.drive, net.physics.blocks)
        with _neural_amp(device, meta["precision"], amp):
            trial = CompileTrial(net, meta["compile"] and saved.get("compile_status") != "fallback_eager",
                                 lambda event: print(json.dumps(event), flush=True))
            try:
                loss, _, _ = _update(lambda: _joint_terms(world, net, words, ds, h, rows, device, use_bank),
                                     opt, params, device, trial)
            finally:
                trial.close()
        # Save a separate snapshot of slots; the next branch must not share
        # optimizer storage with this continuation.
        opt_state = opt.state_dict()
        opt_state["state"] = {i: {k: v.detach().cpu().clone() for k, v in slot.items()}
                              for i, slot in opt_state["state"].items()}
        return {
            "step": _optimizer_step(opt), "loss": loss.item(), "optimizer": opt_state,
            "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        }

    try:
        # A disk-restored branch continues directly. The other branch goes
        # through a fresh save/load at exactly the same live boundary.
        world, net, params, opt = restore(saved)
        with tempfile.TemporaryFile() as buffer:
            torch.save({**saved, "state": net.state_dict(),
                        "optimizer": opt.state_dict(), "rng": _rng_state()}, buffer)
            buffer.seek(0)
            rebound = torch.load(buffer, map_location="cpu", weights_only=False)
        direct = advance(world, net, params, opt)
        del world, net, params, opt
        resumed = advance(*restore(rebound))

        def compare(x, y):
            return {
                "step_match": x["step"] == y["step"] == step + 1,
                "loss_abs_diff": abs(x["loss"] - y["loss"]),
                "parameter_max_abs_diff": _compare_state(x["state"], y["state"]),
                "optimizer_max_abs_diff": _compare_optimizer(x["optimizer"], y["optimizer"]),
            }

        def passes(row):
            return row["step_match"] and all(v <= a.resume_atol for k, v in row.items() if k != "step_match")

        differences = compare(direct, resumed)
        result = {
            "checkpoint": str(checkpoint), "checkpoint_step": step,
            "next_step": resumed["step"], "horizon": h, "batch_rows": rows.tolist(),
            "last_logged_train_loss": saved["last_train"]["loss"],
            "direct_next_loss": direct["loss"], "restored_next_loss": resumed["loss"],
            "replay": differences, "atol": a.resume_atol, "consistent": passes(differences),
        }
        if a.resume_reference_ckpt:
            reference = _load(a.resume_reference_ckpt, require_sha=True)
            if (reference["step"] != step + 1 or reference["meta"] != meta
                    or reference["config"] != saved["config"]):
                raise ValueError("resume reference must be the next step of the same experiment")
            comparative = compare(resumed, {**reference, "loss": reference["last_train"]["loss"]})
            result["reference"] = {"checkpoint": str(a.resume_reference_ckpt), **comparative}
            result["consistent"] = result["consistent"] and passes(comparative)
        return result
    finally:
        _configure_precision("fp32")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--root-cache", required=True)
    p.add_argument("--geometry", required=True)
    p.add_argument("--dynamics", required=True)
    p.add_argument("--heads", nargs="+", metavar="MODE=PATH", default=[])
    p.add_argument("--text-dir", required=True)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--per-parent", type=int, default=0, help="0 evaluates every eligible root")
    p.add_argument("--seed", type=int, default=71, help="parent sampling and policy bootstrap seed")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--resume-check-ckpt", help="joint checkpoint at a resumable boundary")
    p.add_argument("--resume-reference-ckpt", help="optional uninterrupted checkpoint exactly one step later")
    p.add_argument("--batch-manifest", help="original train manifest for the resume probe")
    p.add_argument("--resume-atol", type=float, default=1e-5)
    p.add_argument("--check-resume", action="store_true", help="use the M10 head as the resume probe")
    p.add_argument("--resume-only", action="store_true", help="run only the resume probe")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if min(a.per_parent, a.seed, a.resume_atol) < 0:
        p.error("invalid per-parent count, seed or resume tolerance")
    if a.resume_only and not a.resume_check_ckpt:
        p.error("--resume-only requires --resume-check-ckpt")
    if a.resume_reference_ckpt and not (a.resume_check_ckpt or a.check_resume):
        p.error("--resume-reference-ckpt requires a resume check")
    try:
        paths = {} if a.resume_only else _heads(a.heads)
    except ValueError as exc:
        p.error(str(exc))
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else 0)
    _configure_precision("fp32")
    ds = LiberoDataset(a.dataset, split=a.split, lag=2)
    geometry = _load(a.geometry)
    dynamics = _load(a.dynamics)
    _check_world_blob(ds, geometry)
    bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=dynamics)
    geometry_state = _world_state(geometry)
    for name, value in _world_state(dynamics).items():
        if not name.startswith("predictor.") and (
            name not in geometry_state or not torch.equal(geometry_state[name], value)
        ):
            raise ValueError(f"dynamics checkpoint changed frozen geometry tensor: {name}")
    del geometry, geometry_state
    words = TaskTable(ds, a.text_dir, device)
    result = {}
    if paths:
        world = _cached_predictor(ds, device, a.dynamics, dynamics)
        heads, info = _load_heads(paths, ds, device, words, world, a.dynamics, dynamics, bank.manifest["roots_sha256"])
        result = evaluate(a, ds, device, world, bank, words, heads)
        result["heads"] = info
        del heads, world
    ckpt = a.resume_check_ckpt or (paths["M10"] if a.check_resume else None)
    if ckpt:
        result["resume"] = check_resume(a, device, bank, words, dynamics, ckpt)
    result["geometry_sha256"] = bank.manifest["geometry_ckpt_sha256"]
    result["root_cache_sha256"] = bank.manifest["roots_sha256"]
    result["dynamics_sha256"] = sha256_file(a.dynamics)
    rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    atomic_write_json(a.out, result)
    print(rendered)
    if ckpt and not result["resume"]["consistent"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
