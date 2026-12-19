"""Build merged LIBERO caches or train one paired Opt-3a corrective action head."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import torch

from .. import SCHEMA_VERSION, atomic_write_json, sha256_file
from ..cache import CachedRootBank, build_root_cache, build_visual_cache
from ..dataset import LiberoDataset
from ..train_fast import (
    MODES, TaskTable, _adamw, _atomic_save, _cached_predictor, _canonical_state,
    _compile_submodules, _configure_precision, _install_head, _joint_terms,
    _json_digest, _load, _make_joint, _numbers, _rng_state, _set_center,
    _set_step_lr, _update, _world, _world_state,
)


def _dataset_identity(ds):
    info = ds.manifest.get("corrective", {})
    mvp = info.get("mvp_manifest_sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", mvp) or "filtered_disturb_windows" not in info:
        raise ValueError("Use a merged dataset built with corrective.package_dataset and target filtering")
    return mvp, sha256_file(ds.folder / "manifest.json")


def _retarget_world(ds, blob, kind):
    """Adapt only dataset provenance for loading; keep the checkpoint file intact."""
    if blob.get("kind") != kind:
        raise ValueError(f"Expected a {kind} checkpoint")
    center = blob.get("workspace_center")
    if center is None or not torch.equal(torch.as_tensor(center).cpu(), ds.center):
        raise ValueError(f"{kind} checkpoint workspace_center differs from the merged dataset")
    _, merged = _dataset_identity(ds)
    return {**blob, "dataset_sha256": merged, "meta": {**blob.get("meta", {}), "dataset_sha256": merged}}


def _build_caches(a, ds, visual, roots):
    geom = _retarget_world(ds, _load(a.geometry), "geometry")

    def load_geometry(fold, device, path, **kwargs):
        if Path(path).resolve() != a.geometry.resolve():
            raise ValueError("Unexpected geometry checkpoint path while building root cache")
        return _world(fold, device, path, blob=geom, **kwargs)

    build_visual_cache(ds.folder, visual, gpus=(a.cache_gpu,), batch_size=a.visual_batch_size)
    # build_root_cache imports _world inside the call and hashes the original file.
    # Scope the loader adaptation to this build so the hash still names geometry_1536.pt.
    with patch("exwm_tcc.train_fast._world", new=load_geometry):
        build_root_cache(ds.folder, a.geometry, roots, visual_cache_dir=visual,
                         gpus=(a.cache_gpu,), batch_size=a.root_batch_size)


def _read_sidecar(ds):
    with np.load(ds.folder / "corrective_meta.npz", allow_pickle=False) as data:
        corrective, recovery = (data[k] for k in ("window_is_corrective", "window_is_recovery_region"))
    split = ds.windows["split"]
    if any(x.shape != split.shape or x.dtype != np.bool_ for x in (corrective, recovery)):
        raise ValueError("Corrective sidecar must have one Boolean label per window")
    if np.any(recovery & ~corrective) or np.any(corrective & (split != 0)):
        raise ValueError("Corrective rows must belong to the train fold; recovery is a corrective subset")
    return corrective, recovery


def _make_batch_manifest(ds, a, corrective, recovery, merged_sha):
    n_corr = round(a.batch_size * a.corrective_ratio)
    quotas = (a.batch_size - n_corr, n_corr)
    pools = {}
    for h, rows in ds.pools.items():
        demo, corr = rows[~corrective[rows]], rows[corrective[rows]]
        weights = np.where(recovery[corr], a.recovery_oversample, 1.0)
        if a.recovery_oversample != 1 and len(weights):
            weights = weights / weights.max()
            weights /= weights.sum()
        else:
            weights = None
        pools[h] = ((demo, None), (corr, weights))
    draws = []
    for index in range(a.steps):
        h = 2 if (index + 1) % a.short_period == 0 else 8
        rng = np.random.default_rng([a.seed, index])
        parts = []
        for source, count, (rows, weights) in zip(("demo", "corrective"), quotas, pools[h], strict=True):
            if not count:
                continue
            if not len(rows):
                raise ValueError(f"No H{h} train windows available in the {source} pool")
            # Draw distinct rows first; use replacement only for a short pool.
            distinct = min(count, len(rows))
            parts.append(rng.choice(rows, size=distinct, replace=False, p=weights))
            if distinct < count:
                parts.append(rng.choice(rows, size=count - distinct, replace=True, p=weights))
        batch = rng.permutation(np.concatenate(parts))
        draws.append({"step": index, "horizon": h, "rows": batch.tolist()})
    return {"schema_version": SCHEMA_VERSION, "kind": "corrective_joint_batches", "split": "train",
            "seed": a.seed, "steps": a.steps, "global_batch": a.batch_size,
            "short_period": a.short_period, "corrective_ratio": a.corrective_ratio,
            "corrective_rows_per_batch": n_corr, "recovery_oversample": a.recovery_oversample,
            "dataset_sha256": merged_sha, "draws": draws}


def _batch_manifest(ds, a, path, merged_sha):
    corrective, recovery = _read_sidecar(ds)
    manifest = _make_batch_manifest(ds, a, corrective, recovery, merged_sha)
    if path.exists():
        if LiberoDataset.load_batch_manifest(path) != manifest:
            raise ValueError(f"Existing batch manifest differs from the requested paired run: {path}")
    else:
        LiberoDataset.save_batch_manifest(path, manifest)
    return manifest


def _check_physics(state, dynamics):
    """Compare predictor weights byte for byte, including the workspace buffer."""
    expected = {"physics." + name.removeprefix("predictor."): tensor
                for name, tensor in _world_state(dynamics).items() if name.startswith("predictor.")}
    if not expected or set(expected) != {name for name in state if name.startswith("physics.")}:
        raise ValueError("Head physics state keys differ from the frozen dynamics checkpoint")
    for name, ref in expected.items():
        actual = state[name].detach().cpu()
        if (ref.shape != actual.shape or ref.dtype != actual.dtype
                or not torch.equal(ref.reshape(-1).view(torch.uint8), actual.reshape(-1).view(torch.uint8))):
            raise ValueError(f"Head changed frozen dynamics tensor: {name}")


def _mvp_root_sha(a, mvp_sha, bank, dyn_meta):
    geometry_sha = bank.manifest["geometry_ckpt_sha256"]
    if not a.mvp_root_cache:
        return dyn_meta.get("root_cache_sha256")
    directory = a.mvp_root_cache
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    digest = sha256_file(directory / "roots.pt")
    if (manifest["dataset_manifest_sha256"] != mvp_sha or manifest["roots_sha256"] != digest
            or manifest["geometry_ckpt_sha256"] != geometry_sha):
        raise ValueError("--mvp-root-cache must match the source MVP dataset and geometry")
    return digest


def _validate(net, run, val, batch_size, seed):
    net.eval()
    try:
        with torch.no_grad():
            rows = []
            for horizon, offset in ((2, 3), (8, 0)):
                count = min(batch_size, len(val.groups[horizon]))
                _, take = val.draw(seed, offset, count)
                rows.append(_numbers(run(val, horizon, take)))
            return {k: (rows[0][k] + rows[1][k]) / 2 for k in rows[0]}
    finally:
        net.train()
        net.physics.eval()


def _train(a, ds, root_cache):
    from ..eval_fast import _check_head

    mvp_sha, merged_sha = _dataset_identity(ds)
    dyn_sha = sha256_file(a.dynamics)
    dyn = _load(a.dynamics)
    adapted = _retarget_world(ds, dyn, "dynamics")
    dyn_meta = dyn["meta"]
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    _configure_precision("fp32")
    bank = CachedRootBank(root_cache, device)
    geometry_sha = bank.manifest["geometry_ckpt_sha256"]
    if any(digest is not None and digest != geometry_sha for digest in
           (dyn_meta.get("geometry_sha256"), sha256_file(a.geometry) if a.geometry else None)):
        raise ValueError("Root cache and frozen dynamics must share the geometry checkpoint")
    mvp_root_sha = _mvp_root_sha(a, mvp_sha, bank, dyn_meta)
    bank.bind(ds, with_history=True)
    val = LiberoDataset(ds.folder, split="val", lag=ds.lag, verify_sha=False) if a.val_every else None
    if val is not None:
        bank.bind(val, with_history=True)

    world = _cached_predictor(ds, device, a.dynamics, blob=adapted)
    words = TaskTable(ds, a.text_dir, device)
    net = _make_joint(world, ds, device, a.mode, words, a.seed)
    init_sha, joint_fix = None, {}
    if a.init_head:
        init = _load(a.init_head)
        init_meta = init["meta"]
        if (init.get("dataset_sha256") or init_meta.get("dataset_sha256")) != mvp_sha:
            raise ValueError("--init-head must use the source MVP dataset")
        # Reuse the evaluator checks for dynamics, task table, lag and split;
        # adapt only the manifest identity for the merged dataset object.
        _check_head(ds, {**init, "dataset_sha256": merged_sha}, words, dyn_sha, _world_state(dyn))
        _install_head(net, init)
        if "arm_center" in init and not torch.equal(init["arm_center"], init["state"]["arm_center"]):
            raise ValueError("Initial checkpoint has inconsistent arm center")
        if a.keep_mvp_arm_scale:
            net.calibrate(net.arm_center, net.arm_scale)
        else:
            net.calibrate(*ds.scale())
        joint_fix = init_meta.get("joint_entity_fix") or {}
        init_sha = sha256_file(a.init_head)
    _set_center(net.physics, ds)
    _check_physics(net.state_dict(), dyn)
    net._joint_entity_fix = joint_fix
    net._dyn_entity_fix = dyn_meta.get("dyn_entity_fix") or {}
    params = [p for p in net.parameters() if p.requires_grad]
    opt = _adamw(params, False, a.lr, a.weight_decay)

    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = a.batch_manifest or out / "batch_manifest.json"
    draws = _batch_manifest(ds, a, manifest_path, merged_sha)
    meta = {"seed": a.seed, "world_seed": world.seed, "steps": a.steps, "batch_size": a.batch_size,
            "batch_manifest_sha256": _json_digest(draws), "split": ds.split, "lag": ds.lag,
            "precision": "fp32", "fused_adamw": False, "variant": net.cfg.variant,
            "short_period": a.short_period, "compile_submodules": a.compile_submodules,
            "base_lr": a.lr, "min_lr": a.min_lr, "lr_schedule": a.lr_schedule,
            "weight_decay": a.weight_decay, "warmup_frac": a.warmup_frac,
            "dataset_sha256": mvp_sha, "corrective_dataset_sha256": merged_sha,
            "corrective_ratio": a.corrective_ratio, "recovery_oversample": a.recovery_oversample,
            "init_head_sha256": init_sha, "keep_mvp_arm_scale": a.keep_mvp_arm_scale,
            "geometry_sha256": geometry_sha, "dynamics_sha256": dyn_sha, "text_sha256": words.sha256,
            "root_cache_sha256": mvp_root_sha, "corrective_root_cache_sha256": bank.manifest["roots_sha256"],
            "joint_entity_fix": net._joint_entity_fix, "dyn_entity_fix": net._dyn_entity_fix}

    def run(fold, h, rows):
        return _joint_terms(world, net, words, fold, h, rows, device, bank)

    logs, eager = [], []
    compile_ctx = (_compile_submodules(world.predictor, net, eager_forwards=eager,
                                       compile_joint_blocks=joint_fix.get("mode", "none") == "none")
                   if a.compile_submodules else nullcontext(()))
    with compile_ctx as compiled:
        for step, draw in enumerate(draws["draws"], start=1):
            h, rows = draw["horizon"], np.asarray(draw["rows"], dtype=np.int64)
            lr = _set_step_lr(opt, meta, step)
            loss, terms, norm = _update(lambda: run(ds, h, rows), opt, params, device)
            row = {"step": step, "lr": lr, "horizon": h, "loss": float(loss),
                   "grad_norm": float(norm.detach()), "train_joint": _numbers(terms)}
            if val is not None and (step % a.val_every == 0 or step == a.steps):
                with ExitStack() as stack:
                    for module, forward in eager:
                        stack.enter_context(patch.object(module, "forward", forward))
                    row["val_joint"] = _validate(net, run, val, a.batch_size, a.seed)
            logs.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            if step % a.save_every == 0 or step == a.steps:
                state = _canonical_state(net.state_dict())
                _check_physics(state, dyn)
                path = out / f"{a.mode}_{step}.pt"
                _atomic_save(path, {"kind": "joint", "step": step, "state": state,
                                    "optimizer": opt.state_dict(), "rng": _rng_state(),
                                    "meta": {**meta, "lr": lr}, "dataset_sha256": mvp_sha,
                                    "workspace_center": ds.center, "batch_manifest": str(manifest_path.resolve()),
                                    "config": asdict(net.cfg), "arm_center": state["arm_center"],
                                    "arm_scale": state["arm_scale"], "last_train": row,
                                    "compile_status": "compiled_submodules" if compiled else "eager"})
                atomic_write_json(out / f"train_log_{a.mode}.json", {"meta": meta, "logs": logs})


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--stage", choices=("joint",))
    action.add_argument("--build-caches", action="store_true")
    action.add_argument("--verify-only", action="store_true", help="Verify both LiberoDataset folds with SHA checks")
    p.add_argument("--out-dir", "--out", type=Path)
    p.add_argument("--geometry", type=Path)
    p.add_argument("--dynamics", type=Path)
    p.add_argument("--text-dir", type=Path)
    p.add_argument("--visual-cache", type=Path)
    p.add_argument("--root-cache", type=Path)
    p.add_argument("--mvp-root-cache", type=Path, help="Original MVP roots for eval_fast checkpoint checks")
    p.add_argument("--cache-gpu", type=int, default=0, help="CUDA index after applying CUDA_VISIBLE_DEVICES")
    p.add_argument("--visual-batch-size", type=int, default=64)
    p.add_argument("--root-batch-size", type=int, default=32)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--device", default="cuda")
    p.add_argument("--corrective-ratio", type=float, default=.30)
    p.add_argument("--recovery-oversample", type=float, default=1.)
    p.add_argument("--batch-manifest", type=Path, help="Share this path across all four training modes")
    p.add_argument("--init-head", type=Path,
                   help="Warm start from an MVP head; run eval_fast per mode when init hashes differ")
    p.add_argument("--keep-mvp-arm-scale", action="store_true", help="Retain the initial head's arm center and scale")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--steps", type=int, default=1536)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    p.add_argument("--warmup-frac", type=float, default=.05)
    p.add_argument("--short-period", type=int, default=4)
    p.add_argument("--compile-submodules", action="store_true")
    p.add_argument("--val-every", type=int, default=0)
    p.add_argument("--save-every", type=int, default=256)
    p.add_argument("--seed", type=int, default=71)
    return p


def main(argv=None):
    p = _parser()
    a = p.parse_args(argv)
    if a.verify_only:
        for split in ("train", "val"):
            LiberoDataset(a.dataset, split=split, verify_sha=True)
        print("Verified merged train and validation folds")
        return 0
    if a.build_caches:
        if not a.geometry or (not a.out_dir and not (a.visual_cache and a.root_cache)):
            p.error("--build-caches requires --geometry and cache output paths (or --out-dir)")
        if min(a.visual_batch_size, a.root_batch_size) < 1 or a.cache_gpu < 0:
            p.error("Invalid cache batch size or GPU index")
        visual = a.visual_cache or a.out_dir / "visual_cache"
        roots = a.root_cache or a.out_dir / "root_cache"
        if (visual.resolve() == roots.resolve() or a.dataset.resolve() in (visual.resolve(), roots.resolve())
                or any(path.exists() and (not path.is_dir() or any(path.iterdir())) for path in (visual, roots))):
            p.error("Cache paths must be distinct new or empty directories")
        _build_caches(a, LiberoDataset(a.dataset, split="train", verify_sha=False), visual, roots)
        return 0
    if not all((a.out_dir, a.root_cache, a.mode, a.dynamics, a.text_dir)):
        p.error("--stage joint requires --out-dir, --root-cache, --mode, --dynamics and --text-dir")
    if a.keep_mvp_arm_scale and not a.init_head:
        p.error("--keep-mvp-arm-scale requires --init-head")
    if (min(a.batch_size, a.steps, a.short_period, a.save_every) < 1 or a.val_every < 0
            or not 0 <= a.seed < 2**32 or not 0 <= a.corrective_ratio <= 1
            or not 1 <= a.recovery_oversample < float("inf")
            or not 0 < a.lr < float("inf") or not 0 <= a.min_lr < float("inf")
            or (a.lr_schedule == "cosine" and a.min_lr > a.lr)
            or not 0 <= a.weight_decay < float("inf") or not 0 <= a.warmup_frac < 1):
        p.error("Invalid batch, training schedule or mixing parameters")
    ds = LiberoDataset(a.dataset, split="train", lag=2, verify_sha=True)
    _train(a, ds, a.root_cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
