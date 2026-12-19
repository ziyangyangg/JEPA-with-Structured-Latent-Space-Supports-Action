"""Evaluate paired LIBERO validation roots and probe joint checkpoint continuation."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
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
    MODES, VARIANTS, CompileTrial, TaskTable, _adamw, _cached_predictor, _check_world_blob,
    _compile_submodules, _configure_precision, _draw, _install_head, _joint_terms, _json_digest, _load,
    _make_joint, _manifest, _neural_amp, _restore_rng, _rng_state, _root_bank,
    _resume_plan, _set_center, _set_step_lr, _update, _world, _world_state,
)


def _heads(entries):
    heads = {}
    for item in entries:
        mode, sep, path = item.partition("=")
        if not sep or not path or mode not in MODES or mode in heads:
            raise ValueError(f"expected one MODE=PATH per arm, got {item!r}")
        heads[mode] = path
    if len(heads) not in (0, 1, 4):
        raise ValueError("provide zero, one, or all four head checkpoints")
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


def _load_heads(paths, ds, device, words, world, dynamics_path, dynamics_blob,
                root_cache_sha=None, variant=None):
    heads, info = {}, {}
    digest = sha256_file(dynamics_path)
    dyn_state = _world_state(dynamics_blob)
    paired = None
    for mode, path in paths.items():
        blob = _load(path)
        _check_head(ds, blob, words, digest, dyn_state, root_cache_sha)
        cfg = {"variant": "main", **blob["config"]}
        match = ({k: v for k, v in cfg.items() if k != "mode"},
                 blob["step"], _resume_plan(blob["meta"]), blob["state"]["arm_center"].tolist(),
                 blob["state"]["arm_scale"].tolist())
        if paired is not None and match != paired:
            raise ValueError("the four heads differ in training plan, step, scale or config")
        paired = match
        net = _make_joint(world, ds, device, mode, words, blob["meta"]["seed"], cfg["variant"])
        _install_head(net, blob)
        _set_center(net.physics, ds)
        net._joint_entity_fix = blob.get("meta", {}).get("joint_entity_fix", {})
        net._dyn_entity_fix = (blob.get("meta", {}).get("dyn_entity_fix")
                               or dynamics_blob.get("meta", {}).get("dyn_entity_fix", {}))
        heads[mode] = net.eval().requires_grad_(False)
        info[mode] = {"checkpoint": str(path), "sha256": sha256_file(path), "step": blob["step"]}
        if cfg["variant"] != "main":
            info[mode]["variant"] = cfg["variant"]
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


def _frozen_variant(net, root, past, lang, records, on, measure):
    # no_contact only changes loss weights. no_goal_gradient only detaches
    # a tensor during the forward, so switching to main in the off view has
    # no additional effect on inference and permits M00/M01 configuration.
    off = copy(net)
    off.cfg = replace(net.cfg, mode="M0" + net.cfg.mode[2], variant="main")
    masked = measure(off.generate(root, lang, past), records)
    if on.keys() != masked.keys():
        raise ValueError("inconsistent frozen-query supervision")
    rows = {}
    for key, metrics in on.items():
        rows[key] = {}
        for name, value in metrics.items():
            if name.startswith("goal_"):
                continue
            other = masked[key][name]
            if (value is None) != (other is None):
                raise ValueError("inconsistent frozen-query support")
            rows[key][name] = None if value is None else [value, other]
    return rows


def _single_policy(mode, rows, average):
    if any(value is not None and not math.isfinite(value)
           for row in rows.values() for value in row.values()):
        raise FloatingPointError("nonfinite policy metric")
    return {name: {**entry, "windows": sum(row[name] is not None for row in rows.values()),
                   mode: {"mean": entry["mean"]}}
            if entry["parents"] else None for name, entry in average(rows).items()}


@torch.no_grad()
def evaluate(a, ds, device, world, bank, words, heads):
    from exwm_joint.code import World
    from exwm_joint.evaluate import average, physical_metrics

    result = {
        "split": ds.split, "lag": ds.lag, "per_parent": a.per_parent,
        "selection_seed": a.seed, "roots": {}, "physical": {}, "workspace_center": ds.center.tolist(),
    }
    if heads:
        from exwm_joint.compare import measure, summarize
        from tools import frozen_query

        result.update(policy={}, frozen_query={})
    for h in (2, 8):
        groups = ds.groups[h]
        if not groups:
            raise ValueError(f"no H{h} roots on the {ds.split} fold")
        rng = np.random.default_rng(a.seed)
        selected = np.concatenate([rng.permutation(group)[:a.per_parent or len(group)]
                                   for group in groups])
        actual = {}
        scores = {mode: {} for mode in heads}
        frozen = {mode: {} for mode in ("M10", "M11") if mode in heads}
        for row in selected:
            rows = np.array([row], dtype=np.int64)
            root, past, records, future = cached_batch(bank, ds, h, rows, with_history=bool(heads))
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
            if heads:
                lang = words.gather(ds, rows)
            for mode, net in heads.items():
                on = measure(net.generate(root, lang, past), records)
                _insert_unique(scores[mode], on)
                if mode in frozen:
                    pair = (frozen_query.score(net, root, past, lang, records)
                            if net.cfg.variant == "main"
                            else _frozen_variant(net, root, past, lang, records, on, measure))
                    _insert_unique(frozen[mode], pair)
        result["roots"][h] = {"windows": len(actual), "parents": len(groups)}
        result["physical"][h] = average(actual)
        if heads:
            if len(heads) == 4:
                result["policy"][h] = summarize(scores, seed=a.seed)
            else:
                mode, rows = next(iter(scores.items()))
                result["policy"][h] = _single_policy(mode, rows, average)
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
    if a.variant is not None and a.variant != saved["config"].get("variant", "main"):
        raise ValueError("resume checkpoint variant mismatch")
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
                         meta["seed"], meta["steps"], meta["batch_size"], meta.get("short_period", 4),
                         switch_oversample=meta.get("switch_oversample", 1.0))
    if _json_digest(manifest) != meta["batch_manifest_sha256"]:
        raise ValueError("resume batch manifest hash mismatch; provide the original --batch-manifest")
    h, rows = _draw(manifest, step)
    _configure_precision(meta["precision"])

    def restore(blob):
        world = (_cached_predictor(ds, device, a.dynamics, dynamics_blob) if use_bank is not None
                 else _world(ds, device, blob=dynamics_blob))
        net = _make_joint(world, ds, device, blob["config"]["mode"], words, meta["seed"],
                          blob["config"].get("variant", "main"))
        _install_head(net, blob)
        _set_center(net.physics, ds)
        net._joint_entity_fix = meta.get("joint_entity_fix", {})
        net._dyn_entity_fix = meta.get("dyn_entity_fix", {}) or dynamics_blob.get("meta", {}).get("dyn_entity_fix", {})
        params = [p for p in net.parameters() if p.requires_grad]
        opt = _adamw(params, meta["fused_adamw"])
        opt.load_state_dict(blob["optimizer"])
        if _optimizer_step(opt) != step:
            raise ValueError("optimizer counters do not agree with the checkpoint step")
        _restore_rng(blob)
        return world, net, params, opt

    def advance(world, net, params, opt):
        amp = (net.blocks, net.text, net.to_z, net.time, net.action_embed, net.read, net.drive, net.physics.blocks)
        targeted = (_compile_submodules(world.predictor, net,
                                        compile_joint_blocks=net._joint_entity_fix.get("mode", "none") == "none")
                    if meta.get("compile_submodules") else nullcontext())
        _set_step_lr(opt, meta, step + 1)
        with _neural_amp(device, meta["precision"], amp), targeted:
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
                "loss_abs_diff": None if y["loss"] is None else abs(x["loss"] - y["loss"]),
                "parameter_max_abs_diff": _compare_state(x["state"], y["state"]),
                "optimizer_max_abs_diff": _compare_optimizer(x["optimizer"], y["optimizer"]),
            }

        def passes(row):
            return row["step_match"] and all(v is None or v <= a.resume_atol
                                             for k, v in row.items() if k != "step_match")

        differences = compare(direct, resumed)
        result = {
            "checkpoint": str(checkpoint), "checkpoint_step": step,
            "next_step": resumed["step"], "horizon": h, "batch_rows": rows.tolist(),
            "last_logged_train_loss": saved["last_train"].get("loss"),
            "direct_next_loss": direct["loss"], "restored_next_loss": resumed["loss"],
            "replay": differences, "atol": a.resume_atol, "consistent": passes(differences),
        }
        if a.resume_reference_ckpt:
            reference = _load(a.resume_reference_ckpt, require_sha=True)
            if (reference["step"] != step + 1
                    or _resume_plan(reference["meta"]) != _resume_plan(meta)
                    or {"variant": "main", **reference["config"]} != {"variant": "main", **saved["config"]}):
                raise ValueError("resume reference must be the next step of the same experiment")
            comparative = compare(resumed, {**reference, "loss": reference["last_train"].get("loss")})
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
    p.add_argument("--heads", nargs="*", metavar="MODE=PATH", default=[])
    p.add_argument("--variant", choices=VARIANTS, help="assert the checkpoint variant (default: detect from checkpoint)")
    p.add_argument("--text-dir", help="required for head evaluation and resume probes")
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
    if a.check_resume and not a.resume_check_ckpt and "M10" not in paths:
        p.error("--check-resume requires an M10 head or --resume-check-ckpt")
    ckpt = a.resume_check_ckpt or (paths["M10"] if a.check_resume else None)
    if (paths or ckpt) and not a.text_dir:
        p.error("--text-dir is required for heads and resume checks")
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else 0)
    _configure_precision("fp32")
    ds = LiberoDataset(a.dataset, split=a.split, lag=2)
    geometry = _load(a.geometry)
    dynamics = _load(a.dynamics)
    dyn_fix = dynamics.get("meta", {}).get("dyn_entity_fix", {})
    _check_world_blob(ds, geometry)
    bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=dynamics)
    geometry_state = _world_state(geometry)
    for name, value in _world_state(dynamics).items():
        if not name.startswith("predictor.") and (
            name not in geometry_state or not torch.equal(geometry_state[name], value)
        ):
            raise ValueError(f"dynamics checkpoint changed frozen geometry tensor: {name}")
    del geometry, geometry_state
    words = TaskTable(ds, a.text_dir, device) if paths or ckpt else None
    result = {}
    if not a.resume_only:
        world = _cached_predictor(ds, device, a.dynamics, dynamics)
        if dyn_fix.get("mode", "none") != "none":
            from .entity_fix import patch_dynamics_entity_attn
            runtime_patch = patch_dynamics_entity_attn(world.predictor, **dyn_fix)
            runtime_patch.__enter__()
            world._entity_fix_patch = runtime_patch
        heads, info = _load_heads(paths, ds, device, words, world, a.dynamics, dynamics,
                                  bank.manifest["roots_sha256"], a.variant) if paths else ({}, {})
        result = evaluate(a, ds, device, world, bank, words, heads)
        if heads:
            result["heads"] = info
        del heads, world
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

