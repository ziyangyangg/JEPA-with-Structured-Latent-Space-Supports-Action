"""Evaluate held-out LIBERO H2 finite differences and native OSC tangents."""

from __future__ import annotations

import argparse
from functools import partial
import json

import numpy as np
import torch

from . import atomic_write_json, sha256_file
from .dataset import LiberoDataset
from .eval_fast import evaluate
from .fd_data import (
    CORE_SLOTS, SLOT_NAMES, command_batch, legal_windows, load_fd, model_slots, paired_delta, positions,
)
from .train_fast import (
    _cached_predictor, _check_world_blob, _configure_precision, _load, _root_bank, _world_state,
)
from .entity_fix import patch_dynamics_entity_attn


COS_MIN_MM = .5
GROUPS = {"all_slots": slice(None), "objects_0_4": slice(0, 5), "robot_tcp_fingers": slice(5, 8)}


def native_jvp(predictor, root, plus, minus, slots):
    """Differentiate continuous OSC6 at each pair's midpoint, keeping both jaws fixed."""
    from exwm_joint.code import World

    midpoint = (plus + minus) * .5
    # World requires one event per interval. Its tangent closure subsequently
    # uses the native rollout_tensors kernel without generating event codes.
    physical = World.from_rollout(predictor(root, command_batch(midpoint), emit_code=True))
    read = partial(positions, slots=slots.repeat_interleave(midpoint.shape[1], dim=0))
    tangent = physical.tangent(predictor, field="U", start=0, end=2, read=read)
    direction = (plus - minus)[..., :6].flatten(0, 1)
    return tangent.jvp(direction).unflatten(0, plus.shape[:2])


def _metrics(pred, target, valid, axes, take, slots, metric):
    # One L2/cosine per root and command axis, flattening valid XYZ coordinates.
    covered = take & valid[:, slots].any(axis=1)
    mask = valid[covered, None, slots, None]
    shape = (int(covered.sum()) * len(axes), 3 * valid[:, slots].shape[1])
    p = np.where(mask, pred[covered][:, axes, slots], 0).reshape(shape)
    y = np.where(mask, target[covered][:, axes, slots], 0).reshape(shape)
    error_mm = np.linalg.norm(p - y, axis=-1) * 1000
    target_mm = np.linalg.norm(y, axis=-1) * 1000
    use = target_mm > COS_MIN_MM
    y_cos, p_cos = y[use], p[use]
    denom = np.linalg.norm(y_cos, axis=1) * np.linalg.norm(p_cos, axis=1)
    dot = np.sum(y_cos * p_cos, axis=1)
    cos = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0).clip(-1, 1)
    result = {
        "pair_count": len(y), "cos_count": int(use.sum()),
        f"{metric}_delta_l2_mm": float(error_mm.mean()) if len(y) else None,
        f"{metric}_cos_sim": float(cos.mean()) if len(cos) else None,
    }
    if metric == "fd":
        result["fd_zero_l2_mm"] = float(target_mm.mean()) if len(y) else None
    return result


def _breakdown(pred, target, valid, active, metric):
    n_axes = pred.shape[1]
    axes = {("overall_7d" if n_axes == 7 else "overall_0_5"): np.arange(n_axes),
            "translation_0_2": np.arange(3), "rotation_3_5": np.arange(3, 6)}
    if n_axes == 7:
        axes["gripper_6"] = np.array([6])
    axes.update({f"per_axis_{i}": np.array([i]) for i in range(n_axes)})
    out = {}
    all_rows = np.ones(len(active), dtype=bool)
    for name, axis in axes.items():
        groups = {}
        for group, slots in GROUPS.items():
            entry = _metrics(pred, target, valid, axis, all_rows, slots, metric)
            if metric == "fd":
                entry.update(contact_active=_metrics(pred, target, valid, axis, active, slots, metric),
                             free_space=_metrics(pred, target, valid, axis, ~active, slots, metric))
            groups[group] = entry
        out[name] = groups
    return out


@torch.no_grad()
def score_pairs(world, bank, device, data, chosen, slots, batch_size):
    if not len(chosen):
        raise ValueError("FD dataset has no roots on the requested split")
    fd_parts, jvp_parts = [], []
    for i in range(0, len(chosen), batch_size):
        rows = chosen[i:i + batch_size]
        root = bank.gather_root(data["root_frame_idx"][rows])
        plus = torch.as_tensor(data["u_plus"][rows], device=device)
        minus = torch.as_tensor(data["u_minus"][rows], device=device)
        slot_idx = torch.as_tensor(slots[i:i + len(rows)].clip(min=0), device=device)
        fd_parts.append(paired_delta(world.predictor, root, plus, minus, slot_idx).cpu().numpy())
        jvp_parts.append(native_jvp(world.predictor, root, plus[:, :6], minus[:, :6], slot_idx).cpu().numpy())
    fd, jvp = np.concatenate(fd_parts), np.concatenate(jvp_parts)
    if not (np.isfinite(fd).all() and np.isfinite(jvp).all()):
        raise FloatingPointError("Nonfinite native prediction or tangent")
    target = data["pos_plus"][chosen] - data["pos_minus"][chosen]
    source_valid = data["slot_valid"][chosen]
    valid, active = source_valid & (slots >= 0), data["contact_active"][chosen]
    return {
        "roots": len(chosen), "parents": len(set(data["parent_id"][chosen])),
        "teacher_slots": CORE_SLOTS, "slot_names": SLOT_NAMES,
        "slot_source_valid_counts": source_valid.sum(axis=0).tolist(),
        "slot_matched_counts": valid.sum(axis=0).tolist(),
        "cos_min_true_delta_l2_mm_exclusive": COS_MIN_MM,
        "cos_zero_prediction": 0.0,
        "pair_reduction": "mean per-root per-axis L2 over valid world XYZ slots",
        "contact_active_definition": "root boundary recorded finger/object or bowl/plate contact",
        "contact_same_h2_count_per_axis": data["contact_same"][chosen].sum(axis=0).tolist(),
        "fd": _breakdown(fd, target, valid, active, "fd"),
        "jvp": _breakdown(jvp, target[:, :6], valid, active, "jvp"),
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "root-cache", "geometry", "dynamics", "fd-data", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--text-dir", help="accepted for eval_fast CLI parity; physical metrics need no text encoder")
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8, help="FD roots per native predictor batch")
    p.add_argument("--seed", type=int, default=71, help="GC0 window ordering, with every window scored")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if a.batch_size < 1 or a.seed < 0:
        p.error("Expected a positive batch size and nonnegative seed")
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else 0)
    _configure_precision("fp32")
    ds = LiberoDataset(a.dataset, split=a.split, lag=2)
    data, fd_sha = load_fd(a.fd_data, ds)
    geometry, dynamics = _load(a.geometry), _load(a.dynamics)
    if dynamics.get("kind") != "dynamics":
        raise ValueError("--dynamics requires a dynamics checkpoint")
    _check_world_blob(ds, geometry)
    bank = _root_bank(ds, device, a.root_cache, geometry=a.geometry, dynamics_blob=dynamics)
    frozen_geo = {k: v for k, v in _world_state(geometry).items() if not k.startswith("predictor.")}
    frozen_dyn = {k: v for k, v in _world_state(dynamics).items() if not k.startswith("predictor.")}
    if frozen_geo.keys() != frozen_dyn.keys() or any(not torch.equal(v, frozen_dyn[k]) for k, v in frozen_geo.items()):
        raise ValueError("Dynamics checkpoint changed frozen geometry tensors")
    del geometry, frozen_geo, frozen_dyn
    world = _cached_predictor(ds, device, a.dynamics, dynamics)
    dyn_fix = dynamics.get("meta", {}).get("dyn_entity_fix", {"mode": "none"})
    del dynamics
    chosen = np.flatnonzero(data["split"] == (0 if ds.split == "train" else 1))
    legal = legal_windows(ds.manifest, ds.frames, ds.windows)
    slots = model_slots(ds, bank, data["root_frame_idx"][chosen], device, legal)
    with patch_dynamics_entity_attn(world.predictor, **dyn_fix):
        scores = score_pairs(world, bank, device, data, chosen, slots, a.batch_size)
        a.per_parent = 0
        gc0 = evaluate(a, ds, device, world, bank, None, {})
    result = {
        "split": a.split,
        "geometry_sha256": bank.manifest["geometry_ckpt_sha256"],
        "root_cache_sha256": bank.manifest["roots_sha256"],
        "dynamics_sha256": sha256_file(a.dynamics),
        "dyn_entity_fix": dyn_fix,
        "fd_pairs_sha256": fd_sha,
        **scores,
        "gc0": {"roots": gc0["roots"], "physical": gc0["physical"]},
    }
    rendered = json.dumps(result, indent=2, allow_nan=False)
    atomic_write_json(a.out, result)
    print(rendered)


if __name__ == "__main__":
    main()
