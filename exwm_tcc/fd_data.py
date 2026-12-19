"""Shared LIBERO H2 counterfactual data and native predictor readout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import SCHEMA_VERSION, sha256_file

FD_SCHEMA = "exwm-tcc-libero-h2-fd-v1"
CORE_SLOTS = (0, 1, 2, 3, 4, 16, 17, 18)
TCP_SITE = "gripper0_grip_site"
FINGER_BODIES = ("gripper0_leftfinger", "gripper0_rightfinger")
SLOT_NAMES = tuple(f"object_selection[{i}]" for i in range(5)) + (TCP_SITE, *FINGER_BODIES)
STRATA = ("contact_active", "pre_contact_1_4", "moving", "static")
DT_NS = 50_000_000


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def legal_windows(manifest, frames, windows):
    """Map global frames to unique window rows with three same-episode successors."""
    if (manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("split_assertions", {}).get("parent_intersection_empty") is not True
            or manifest.get("config", {}).get("dt_ns") != DT_NS):
        raise ValueError("Expected parent-disjoint LIBERO replay at 20 Hz")
    parents = [set(manifest[f"{split}_parent_ids"]) for split in ("train", "val")]
    episodes = [set(manifest[f"{split}_episode_ids"]) for split in ("train", "val")]
    if parents[0] & parents[1] or episodes[0] & episodes[1]:
        raise ValueError("LIBERO parent or episode overlap between splits")
    result = {}
    for row, (root, horizon) in enumerate(zip(windows["root_frame_idx"], windows["horizon_pool"], strict=True)):
        f, h = int(root), int(horizon)
        if h not in (2, 8) or not 18 <= f < len(frames["split"]):
            raise ValueError("Invalid LIBERO root or horizon")
        episode_idx = int(frames["episode_idx"][f])
        meta = manifest["episodes"][episode_idx]
        local = int(frames["step_in_ep"][f])
        if local < 18 or local + h >= meta["frames"] or f + h >= len(frames["split"]):
            raise ValueError("LIBERO window crosses an episode boundary")
        split = int(windows["split"][row])
        if (split not in (0, 1) or split != meta["split"]
                or windows["parent_id"][row] != meta["parent_id"]
                or windows["episode_uid"][row] != meta["episode_uid"]
                or int(windows["task_idx"][row]) != meta["task_idx"]
                or meta["parent_id"] not in parents[split]
                or meta["episode_uid"] not in episodes[split]
                or windows["prev_frame_idx"][row] != f - 2
                or not np.array_equal(windows["post_frame_idx"][row, :h], np.arange(f + 1, f + h + 1))):
            raise ValueError("LIBERO window metadata differs from its source episode")
        if local + 3 >= meta["frames"]:
            continue
        end = f + max(3, h) + 1
        history = slice(f - 18, end)
        if (not np.all(frames["episode_idx"][history] == episode_idx)
                or not np.all(frames["task_idx"][history] == meta["task_idx"])
                or not np.all(frames["split"][history] == split)
                or not np.array_equal(frames["step_in_ep"][history], np.arange(local - 18, local + end - f))
                or not np.all(np.diff(frames["time_ns"][f:end]) == DT_NS)
                or f in result):
            raise ValueError("LIBERO window has inconsistent frames, clock or duplicate root")
        result[f] = row
    return result


def nominal_commands(frames, roots):
    indices = np.asarray(roots, dtype=np.int64)[..., None] + np.arange(2)
    return np.asarray(frames["actions"][indices], dtype=np.float32)


def command_pairs(nominal, eps_trans, eps_rot):
    """Axis-major FP32 commands [7,2,7] with only the first tick perturbed."""
    nominal = np.asarray(nominal, dtype=np.float32)
    if (nominal.shape != (2, 7) or not np.isfinite(nominal).all()
            or (np.abs(nominal) > 1).any() or not (np.abs(nominal[:, 6]) == 1).all()):
        raise ValueError("Expected two normalized OSC commands with binary jaws")
    if not (0 < eps_trans <= 1 and 0 < eps_rot <= 1):
        raise ValueError("Expected positive perturbations up to 1")
    plus = np.repeat(nominal[None], 7, axis=0)
    minus = plus.copy()
    for axis, eps in enumerate((eps_trans,) * 3 + (eps_rot,) * 3):
        plus[axis, 0, axis] = min(1., float(nominal[0, axis]) + eps)
        minus[axis, 0, axis] = max(-1., float(nominal[0, axis]) - eps)
        # Float32 rounding can shrink the clipped span by one ULP.
        if float(plus[axis, 0, axis]) - float(minus[axis, 0, axis]) < eps:
            if plus[axis, 0, axis] < 1:
                limit = min(1., float(minus[axis, 0, axis]) + eps)
                plus[axis, 0, axis] = min(1., np.nextafter(np.float32(limit), np.float32(1.)))
            else:
                limit = max(-1., float(plus[axis, 0, axis]) - eps)
                minus[axis, 0, axis] = max(-1., np.nextafter(np.float32(limit), np.float32(-1.)))
        if float(plus[axis, 0, axis]) - float(minus[axis, 0, axis]) < eps:
            raise ValueError("OSC perturbation is too small for the float32 command span")
    plus[6, 0, 6], minus[6, 0, 6] = 1., -1.
    return plus, minus


def load_fd(folder, ds):
    """Verify artifact identity, support, split and exact dataset commands."""
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    digest = sha256_file(folder / "fd_pairs.npz")
    if (meta.get("schema_version") != FD_SCHEMA
            or meta.get("dataset_manifest_sha256") != sha256_file(ds.folder / "manifest.json")
            or meta.get("fd_pairs_sha256") != digest
            or meta.get("parent_intersection_empty") is not True
            or meta.get("teacher_slots") != list(CORE_SLOTS)
            or meta.get("slot_names") != list(SLOT_NAMES)
            or meta.get("position_units") != "m" or meta.get("reference_frame") != "world"
            or not 0 <= meta.get("repeat_max_err", float("inf")) < 1e-10):
        raise ValueError("FD manifest, SHA-256 or physical contract mismatch")
    data = load_npz(folder / "fd_pairs.npz")
    n = len(data["root_frame_idx"])
    shapes = {
        "root_frame_idx": ((n,), np.dtype("int64")), "split": ((n,), np.dtype("uint8")),
        "slot_valid": ((n, 8), np.dtype("bool")), "contact_same": ((n, 7), np.dtype("bool")),
        "contact_active": ((n,), np.dtype("bool")),
        "u_nom": ((n, 2, 7), np.dtype("float32")),
        "u_plus": ((n, 7, 2, 7), np.dtype("float32")),
        "u_minus": ((n, 7, 2, 7), np.dtype("float32")),
        "pos_plus": ((n, 7, 8, 3), np.dtype("float64")),
        "pos_minus": ((n, 7, 8, 3), np.dtype("float64")),
    }
    for key, (shape, dtype) in shapes.items():
        a = data.get(key)
        if a is None or a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Invalid FD field: {key}")
    for key in ("parent_id", "stratum"):
        a = data.get(key)
        if a is None or a.shape != (n,) or a.dtype.kind != "U":
            raise ValueError(f"Invalid FD field: {key}")
    roots = data["root_frame_idx"]
    legal = legal_windows(ds.manifest, ds.frames, ds.windows)
    if not n or len(set(roots)) != n or any(f not in legal for f in roots):
        raise ValueError("FD contains duplicate frames or roots outside the legal pools")
    rows = np.array([legal[f] for f in roots], dtype=np.int64)
    expected_valid = np.concatenate((ds.frames["obj_valid"][roots], np.ones((n, 3), dtype=bool)), axis=1)
    if (not np.array_equal(data["split"], ds.windows["split"][rows])
            or not np.array_equal(data["parent_id"], ds.windows["parent_id"][rows])
            or not np.array_equal(data["slot_valid"], expected_valid)
            or not np.isin(data["stratum"], STRATA).all()
            or not np.array_equal(data["contact_active"], data["stratum"] == STRATA[0])
            or not np.array_equal(data["u_nom"], nominal_commands(ds.frames, roots))):
        raise ValueError("FD root metadata differs from LIBERO replay")
    for i, nominal in enumerate(data["u_nom"]):
        plus, minus = command_pairs(nominal, meta["eps_trans"], meta["eps_rot"])
        if not np.array_equal(plus, data["u_plus"][i]) or not np.array_equal(minus, data["u_minus"][i]):
            raise ValueError("FD commands do not match their documented perturbations")
    return data, digest


def command_batch(u):
    import torch

    from exwm_core.model.predictor_v9 import CommandBatch

    return CommandBatch.from_ns(u, u.new_full(u.shape[:-1], DT_NS, dtype=torch.int64))


def model_slots(ds, bank, roots, device, legal):
    """Bind teacher slots to model slots once per H0, as native GC0 does."""
    import torch

    from exwm_core.bridge.binding import bind

    rows = np.asarray([legal[f] for f in roots], dtype=np.int64)
    ids = np.empty((len(roots), len(CORE_SLOTS)), dtype=np.int64)
    horizons = ds.windows["horizon_pool"][rows]
    for h in (2, 8):
        group = np.flatnonzero(horizons == h)
        for chunk in np.array_split(group, max(1, (len(group) + 31) // 32)):
            if not len(chunk):
                continue
            h0 = ds.records(h, rows[chunk]).to(device).h0()
            root = bank.gather_root(roots[chunk], h0.keys)
            mapping = bind(root, h0).teacher_to_slot[:, CORE_SLOTS]
            if not torch.equal(mapping[:, 5:], mapping.new_tensor(CORE_SLOTS[5:]).expand(len(chunk), -1)):
                raise ValueError("H0 binding changed the fixed TCP/finger roles")
            ids[chunk] = mapping.cpu().numpy()
    return ids


def positions(state, fixed, *, slots):
    """Read the mapped slots in teacher order, in world metres."""
    return state.physical.origin_ref.gather(1, slots[..., None].expand(-1, -1, 3))


def paired_delta(predictor, root, plus, minus, slots):
    import torch

    u = torch.stack((plus, minus), dim=-3).reshape(len(plus), -1, *plus.shape[-2:])
    roll = predictor(root, command_batch(u))
    endpoints = positions(roll.states[-1], roll.root.snapshot.fixed,
                          slots=slots.repeat_interleave(u.shape[1], dim=0))
    endpoints = endpoints.reshape(*plus.shape[:-2], 2, *endpoints.shape[-2:])
    return endpoints[..., 0, :, :] - endpoints[..., 1, :, :]
