"""PyTorch adapter exposing LIBERO records through EX-WM's native fit API."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from . import SCHEMA_VERSION, sha256_file


def records_to(records, device):
    """Mirror PhysicalRecords.to, allowing CUDA copies to share a stream barrier."""
    def move(tensor):
        return tensor.to(device, non_blocking=True)

    def label(value):
        return replace(value, values=move(value.values), valid=move(value.valid))

    query = records.query
    boundary = records.boundary
    events = records.events
    boundary_values = {}
    for field in fields(boundary):
        value = getattr(boundary, field.name)
        boundary_values[field.name] = move(value) if torch.is_tensor(value) else label(value)
    return replace(
        records,
        query=replace(query, u=move(query.u), dt_s=move(query.dt_s), known=move(query.known)),
        prefix=move(records.prefix),
        boundary=replace(boundary, **boundary_values),
        events=replace(events, **{
            name: label(value) for name in ("edges", "dual", "global_events")
            if (value := getattr(events, name)) is not None
        }) if events is not None else None,
    )


class _LiberoBank:
    def __init__(self, owner: "LiberoDataset"):
        self.owner = owner
        self.tool = owner._calibration()
        self.rgb = np.load(owner.folder / "rgb.npy", mmap_mode="r" if not owner.preload_rgb else None)

    def indices(self, frame_ids):
        ids = np.asarray(frame_ids, dtype=np.int64)
        if ids.ndim != 1 or (ids < 0).any() or (ids >= len(self.owner.frames["prop18"])).any():
            raise ValueError("Invalid LIBERO frame indices")
        return ids

    def window(self, frame_indices, device="cpu"):
        from exwm_core.bridge.routes import move
        from exwm_core.model import encoder as E

        ids = self.indices(frame_indices)
        d = self.owner.frames
        offsets = np.arange(-16, 1, dtype=np.int64)
        hist = ids[:, None] + offsets[None]
        if (hist < 0).any():
            raise ValueError("Insufficient history for requested frame")
        anchors = hist[:, [0, 10, 14, 16]]
        rgb = np.asarray(self.rgb[anchors], dtype=np.uint8)
        q = torch.from_numpy(np.ascontiguousarray(d["prop18"][hist], dtype=np.float32))
        # The stored action at frame j moves state j to j+1. For states
        # f-16..f, the 16 issued commands are actions[f-16..f-1].
        actions = np.asarray(d["actions"][hist[:, :-1]], dtype=np.float32)
        state_times = torch.arange(-16, 1, dtype=torch.float32).mul_(0.05).expand(len(ids), -1)
        rv = torch.ones_like(q, dtype=torch.bool)
        av = torch.ones((len(ids), 16, 7), dtype=torch.bool)
        tcam = state_times[:, [0, 10, 14, 16], None].expand(-1, -1, 2).contiguous()
        cv = torch.ones_like(tcam, dtype=torch.bool)
        # LIBERO HDF5 does not ship camera calibration in the documented schema.
        calib = torch.zeros_like(cv)
        intrinsics = q.new_zeros(2, 3, 3)
        extrinsics = q.new_zeros(2, 4, 4)
        cameras = E.CameraHistory("world", torch.from_numpy(np.ascontiguousarray(rgb)), tcam, cv, calib, intrinsics, extrinsics)
        robot = E.RobotHistory("D293_OSC", "world", q, rv, state_times, torch.from_numpy(np.ascontiguousarray(actions)), av)
        return move(E.ObservationWindow(cameras, robot), device)

    def calibrate(self, root):
        # LIBERO's train-only affine calibration is represented in D293's exact
        # tool type. Empty parents mean this is a dataset-level transform rather
        # than an ancestor-exclusion claim; split membership is enforced here.
        tool = self.tool
        from exwm_core.model.predictor_data import D293FingerCalibration
        return D293FingerCalibration(tool.slope.to(root.latent.values.device), tool.offset_m.to(root.latent.values.device), frozenset()).apply(root)


class LiberoDataset:
    """Read a replay folder and provide Fit-compatible LIBERO physical supervision."""

    def __init__(self, folder, split="train", lag=2, verify_sha=True, preload_rgb=False):
        if split not in ("train", "val") or lag not in (0, 1, 2, 4, 8):
            raise ValueError("split must be train/val and lag one of 0,1,2,4,8")
        self.folder = Path(folder).resolve(strict=True)
        self.split, self.lag, self.preload_rgb = split, lag, preload_rgb
        self.manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unknown LIBERO dataset schema")
        if not self.manifest.get("split_assertions", {}).get("parent_intersection_empty"):
            raise ValueError("Manifest does not certify disjoint parent folds")
        if set(self.manifest["train_episode_ids"]) & set(self.manifest["val_episode_ids"]):
            raise ValueError("Train/validation episode overlap")
        if set(self.manifest.get("train_parent_ids", ())) & set(self.manifest.get("val_parent_ids", ())):
            raise ValueError("Train/validation mother-group leakage")
        if verify_sha:
            for name, meta in self.manifest["files"].items():
                path = self.folder / name
                if not path.is_file() or sha256_file(path) != meta["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {name}")
        self.frames = dict(np.load(self.folder / "frames.npz", mmap_mode="r", allow_pickle=False))
        self.windows = dict(np.load(self.folder / "windows.npz", mmap_mode="r", allow_pickle=False))
        self.episode_meta = {x["episode_uid"]: x for x in self.manifest["episodes"]}
        self._task_instruction = {int(i): x["instruction"] for i, x in enumerate(self.manifest["tasks"])}
        self.center = torch.tensor(self.manifest["calibration"]["workspace_center_m"], dtype=torch.float32)
        self._tool_slope = torch.tensor(self.manifest["calibration"]["slope"], dtype=torch.float32)
        self._tool_offset = torch.tensor(self.manifest["calibration"]["offset_m"], dtype=torch.float32)
        if float(self.manifest["calibration"]["max_abs_residual_m"]) >= 1e-5:
            raise ValueError("Unacceptable finger calibration residual")
        self.bank = _LiberoBank(self)
        self._split_code = 0 if split == "train" else 1
        self.pools, self.groups, self.info = {}, {}, {}
        for h in (2, 8):
            take = (self.windows["split"] == self._split_code) & (self.windows["horizon_pool"] == h)
            rows = np.flatnonzero(take)
            if lag:
                roots = self.windows["root_frame_idx"][rows]
                rows = rows[roots >= 16 + lag]
            self.pools[h] = rows.astype(np.int64)
            parents = self.windows["parent_id"][rows].astype(str)
            self.groups[h] = [rows[parents == p] for p in np.unique(parents)]
            self.info[h] = {"eligible": int(take.sum()), "with_requested_history": len(rows), "parents": len(self.groups[h]), "issued_intervals": int(len(rows) * h)}
        self._pool_index = np.zeros(len(self.windows["root_frame_idx"]), np.int8)
        for h, rows in self.pools.items(): self._pool_index[rows] = h
        self._train_arm_mean, self._train_arm_scale = self._compute_train_scale()
        self.instructions = np.asarray([self._task_instruction[int(t)] for t in self.windows["task_idx"]], dtype="U")

    def _calibration(self):
        from exwm_core.model.predictor_data import D293FingerCalibration
        return D293FingerCalibration(self._tool_slope, self._tool_offset, frozenset())

    def _compute_train_scale(self):
        rows = np.flatnonzero(self.windows["split"] == 0)
        vals = []
        for i in rows:
            f = int(self.windows["root_frame_idx"][i]); h = int(self.windows["horizon_pool"][i])
            vals.append(self.frames["actions"][f:f+h, :6])
        a = np.concatenate(vals, axis=0).astype(np.float64) if vals else np.zeros((1, 6))
        return (torch.tensor(a.mean(0), dtype=torch.float32),
                torch.tensor(a.std(0).clip(.01), dtype=torch.float32))

    def scale(self):
        """Return train-fold arm standard deviations, also when this object is val-only."""
        return self._train_arm_mean.clone(), self._train_arm_scale.clone()

    def draw(self, seed, step, global_batch, short_period=4, *, allow_repeat_parents: bool = False):
        if short_period < 1: raise ValueError("short period must be positive")
        h = 2 if step % short_period == short_period - 1 else 8
        if allow_repeat_parents:
            pool = self.pools[h]
            if global_batch <= 0 or not len(pool):
                raise ValueError("batch must be positive and the selected horizon pool nonempty")
            rng = np.random.default_rng([seed, step])
            if global_batch <= len(pool):
                return h, rng.choice(pool, size=global_batch, replace=False)
            return h, np.concatenate((rng.permutation(pool), rng.choice(pool, size=global_batch - len(pool))))
        groups = self.groups[h]
        if not 0 < global_batch <= len(groups): raise ValueError("batch exceeds distinct mother groups")
        rng = np.random.default_rng([seed, step])
        selected = rng.choice(len(groups), size=global_batch, replace=False)
        return h, np.asarray([rng.choice(groups[i]) for i in selected], dtype=np.int64)

    def _key(self, row):
        from exwm_core.model.decoder import SampleKey
        w = self.windows
        return SampleKey(str(w["parent_id"][row]), 0, str(w["episode_uid"][row]) + "@" + str(int(self.frames["step_in_ep"][int(w["root_frame_idx"][row])])), "observed", 0, "D293_OSC", "world", (0, 1), "LIBERO_Spatial_v1")

    @cached_property
    def _finger_gap(self):
        # The legacy 1-D norm uses a dot product. An axis-wise reduction can
        # round differently, so evaluate the same scalar norm once per frame.
        fingers = self.frames["finger_pos"]
        delta = fingers[:, 0] - fingers[:, 1]
        return np.fromiter(map(np.linalg.norm, delta), dtype=np.float32, count=len(delta))

    def records(self, h, k):
        from exwm_core.model import decoder as d
        from exwm_core.model.predictor_data import PhysicalRecords, _storage
        from exwm_core.model.predictor_supervision import EventTargets, TrajectoryFamily
        from exwm_core.model.predictor_v9 import CommandBatch

        k = np.asarray(k, dtype=np.int64)
        if (h not in (2, 8) or k.ndim != 1 or not len(k) or k.min() < 0
                or k.max() >= len(self._pool_index) or not (self._pool_index[k] == h).all()):
            raise ValueError("Requested roots are outside the selected LIBERO horizon pool")

        fr = self.frames
        b = len(k)
        frames = self.windows["root_frame_idx"][k, None] + np.arange(h + 1)
        issued = frames[:, :-1]
        u = fr["actions"][issued].astype("<f4", copy=False)
        if (np.abs(u[..., :6]) > 1 + 1e-6).any():
            raise ValueError("OSC arm command outside [-1,1]")
        u[..., 6] = np.where(u[..., 6] >= 0, 1., -1.)
        query = CommandBatch.from_ns(
            torch.from_numpy(u[:, None]), torch.full((b, 1, h), 50_000_000, dtype=torch.int64),
            ("issued",) * b,
        )
        observed = tuple(self._key(i) for i in k)
        prefixes = [[] for _ in range(h)]
        for key, commands in zip(observed, u, strict=True):
            digest = hashlib.sha256()
            for step, command in enumerate(commands, 1):
                digest.update(command.tobytes())
                prefixes[step - 1].append(
                    replace(key, branch="issued", horizon=step, command_digest=digest.hexdigest())
                )
        keys = tuple(map(tuple, prefixes))

        t = _storage(b, 1, h)
        counts = fr["obj_valid"][frames].sum(-1)
        slots = np.arange(fr["obj_valid"].shape[-1])
        # The source format packs occupied object slots first. Preserve the
        # legacy count-based mask and leave all unsupported values at zero.
        obj = slots < counts[..., None]
        pos = fr["obj_pos"][frames]
        tcp = fr["tcp_pos"][frames]
        rotation = fr["tcp_rot"][frames]
        fingers = fr["finger_pos"][frames]
        origin = int(TrajectoryFamily.ORIGIN)
        family = t.trajectory_family[:, :len(slots)]
        family.masked_fill_(torch.from_numpy(obj.any(axis=1)), origin)
        t.trajectory_family[:, 16:19] = origin

        def objects(label, values):
            valid = obj[(...,) + (None,) * (values.ndim - obj.ndim)]
            label.values[:, 0, :, :len(slots)] = torch.from_numpy(np.where(valid, values, 0))
            label.valid[:, 0, :, :len(slots)] = torch.from_numpy(
                obj[(...,) + (None,) * (label.valid.ndim - 4)]
            )

        def hand(label, values):
            label.values[:, 0, :, 16:19] = torch.from_numpy(values)
            label.valid[:, 0, :, 16:19] = True

        objects(t.position, pos)
        objects(t.rotation, fr["obj_rot"][frames])
        objects(t.velocity, fr["obj_vel"][frames])
        objects(t.omega, fr["obj_omega"][frames])
        rel = np.zeros_like(pos)
        # Preserve the original matrix shape for each occupied body count.
        for count in range(1, len(slots) + 1):
            take = counts == count
            rel[take, :count] = (pos[take, :count] - tcp[take, None]) @ rotation[take]
        objects(t.relative, rel)
        hand(t.position, np.concatenate((tcp[..., None, :], fingers), axis=2))
        hand(t.rotation, rotation[..., None, :, :])
        hand(t.omega, fr["tcp_omega"][frames][..., None, :])
        t.finger_gap.values[:, 0, :, 0] = torch.from_numpy(self._finger_gap[frames])
        t.finger_gap.valid[:] = True

        # This offline replay explicitly has no defensible empty-grasp label.
        event_values = fr["events"][issued].astype(np.float32, copy=False)
        event_valid = fr["event_valid"][issued].astype(np.bool_, copy=False)
        event_label = d.Label(torch.from_numpy(event_values[:, None]), torch.from_numpy(event_valid[:, None]))
        events = EventTargets("D293_V1", global_events=event_label, receipts=keys)
        return PhysicalRecords(observed, query, keys, torch.ones((b, 1, h), dtype=torch.bool), t, events)

    @torch.no_grad()
    def batch(self, net, h, k, device, *, with_history=True):
        from exwm_core.bridge.routes import observed as observe
        from exwm_joint.data import FutureTeacher
        k = np.asarray(k, dtype=np.int64); records = records_to(self.records(h, k), device)
        roots = self.windows["root_frame_idx"][k]
        root_window = self.bank.window(roots, device)
        _, root, _ = observe(net, root_window, records.observed, decode=False)
        root = self.bank.calibrate(root)
        history = ()
        if self.lag and with_history:
            prev = roots - self.lag
            keys = tuple(replace(a, root=str(self.windows["episode_uid"][i])+"@"+str(int(self.frames["step_in_ep"][int(prev[j])])), parent=str(self.windows["parent_id"][i])) for j,(i,a) in enumerate(zip(k,records.observed,strict=True)))
            _, prev_root, _ = observe(net, self.bank.window(prev, device), keys, decode=False)
            history = (self.bank.calibrate(prev_root),)
        future = {}
        for end in sorted({2, h}):
            frame_ids = self.windows["post_frame_idx"][k, end-1]
            win = self.bank.window(frame_ids, device)
            teacher = net.encode(win).latent.values[:, :8].detach()
            future[end] = FutureTeacher(records.keys[end-1], teacher)
        return root, history, records, future

    def get_window_frame_ids(self, k):
        roots = self.windows["root_frame_idx"][np.asarray(k, dtype=np.int64)]
        return roots[:, None] + np.asarray([-16, -6, -2, 0], dtype=np.int64)[None]

    def _switch_window(self, row, horizon):
        root = int(self.windows["root_frame_idx"][row])
        jaw = np.asarray(self.frames["actions"][root:root + horizon, 6])
        return bool(len(jaw) and jaw.min() < jaw.max())

    def build_batch_manifest(self, seed, steps, global_batch, short_period=4, *, allow_repeat_parents: bool = False,
                             switch_oversample: float = 1.0):
        if not np.isfinite(switch_oversample) or switch_oversample < 1.0:
            raise ValueError("switch_oversample must be finite and at least 1")
        draws = []
        # The oversampling path consults these masks for every step. Build
        # each horizon's mask once instead of rescanning action windows.
        switch_masks = {}
        if switch_oversample > 1.0:
            for horizon in (2, 8):
                pool = self.pools[horizon]
                switch_masks[horizon] = np.fromiter(
                    (self._switch_window(int(row), horizon) for row in pool),
                    dtype=np.bool_, count=len(pool),
                )
        for step in range(steps):
            if switch_oversample == 1.0:
                # Keep the legacy RNG calls and manifest byte-for-byte stable.
                h, rows = self.draw(seed, step, global_batch, short_period, allow_repeat_parents=allow_repeat_parents)
            else:
                h = 2 if step % short_period == short_period - 1 else 8
                groups = self.groups[h]
                rng = np.random.default_rng([seed, step])
                flags = np.asarray([
                    bool(switch_masks[h][np.isin(self.pools[h], group)].any())
                    for group in groups
                ], dtype=np.bool_)
                switch_ids, steady_ids = np.flatnonzero(flags), np.flatnonzero(~flags)
                # Weighted, parent-level sampling without replacement. Cap the
                # switch cohort at 60% so repeated demonstrations cannot dominate.
                if allow_repeat_parents:
                    pool = self.pools[h]
                    mask = switch_masks[h]
                    switch_rows, steady_rows = pool[mask], pool[~mask]
                    distinct = min(global_batch, len(pool))
                    if global_batch <= 0 or not len(pool):
                        raise ValueError("batch must be positive and the selected horizon pool nonempty")
                    base = len(switch_rows) / len(pool)
                    desired = min(.60, base * switch_oversample / (1 - base + base * switch_oversample))
                    n_switch = min(len(switch_rows), int(np.floor(global_batch * desired + .5)),
                                   int(np.floor(global_batch * .60)), distinct)
                    n_steady = distinct - n_switch
                    selected = []
                    for candidates, count in ((switch_rows, n_switch), (steady_rows, n_steady)):
                        take = min(count, len(candidates))
                        if take:
                            selected.extend(rng.choice(candidates, size=take, replace=False).tolist())
                    if len(selected) < distinct:
                        remaining = np.setdiff1d(pool, np.asarray(selected, dtype=np.int64), assume_unique=False)
                        selected.extend(rng.choice(remaining, size=distinct-len(selected), replace=False).tolist())
                    rows = np.asarray(selected, dtype=np.int64)
                    if global_batch > distinct:
                        rows = np.concatenate((rows, rng.choice(pool, size=global_batch-distinct, replace=True)))
                else:
                    if not 0 < global_batch <= len(groups):
                        raise ValueError("batch exceeds distinct mother groups")
                    if len(switch_ids) and len(steady_ids):
                        base = len(switch_ids) / len(groups)
                        desired = min(.60, base * switch_oversample / (1 - base + base * switch_oversample))
                        n_switch = min(len(switch_ids), int(np.floor(global_batch * desired + .5)),
                                       int(np.floor(global_batch * .60)))
                    elif len(switch_ids):
                        n_switch = min(global_batch, int(np.floor(global_batch * .60)))
                    else:
                        n_switch = 0
                    chosen = []
                    for candidates, count in ((switch_ids, n_switch), (steady_ids, global_batch - n_switch)):
                        take = min(count, len(candidates))
                        if take:
                            chosen.extend(rng.choice(candidates, size=take, replace=False).tolist())
                    if len(chosen) < global_batch:
                        remaining = np.setdiff1d(np.arange(len(groups)), np.asarray(chosen, dtype=np.int64))
                        chosen.extend(rng.choice(remaining, size=global_batch-len(chosen), replace=False).tolist())
                    pool = self.pools[h]
                    mask = switch_masks[h]
                    rows = np.empty(global_batch, dtype=np.int64)
                    for j, group_id in enumerate(chosen):
                        candidates = groups[group_id]
                        if group_id in switch_ids:
                            candidates = candidates[np.isin(candidates, pool[mask])]
                        rows[j] = rng.choice(candidates)
            draws.append({"step": step, "horizon": h, "rows": rows.tolist()})
        manifest = {"schema_version": SCHEMA_VERSION, "seed": seed, "steps": steps, "global_batch": global_batch, "short_period": short_period, "split": self.split, "draws": draws}
        if switch_oversample > 1.0:
            manifest["switch_oversample"] = float(switch_oversample)
        if allow_repeat_parents:
            manifest["allow_repeat_parents"] = True
        return manifest

    @staticmethod
    def save_batch_manifest(path, manifest):
        from . import atomic_write_json
        atomic_write_json(path, manifest)

    @staticmethod
    def load_batch_manifest(path):
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if value.get("schema_version") != SCHEMA_VERSION: raise ValueError("Unknown batch manifest schema")
        return value

