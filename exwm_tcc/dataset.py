"""PyTorch adapter exposing LIBERO records through EX-WM's native fit API."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import SCHEMA_VERSION, sha256_file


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

    def draw(self, seed, step, global_batch, short_period=4):
        if short_period not in (4, 16): raise ValueError("unknown prefix schedule")
        h = 2 if step % short_period == short_period - 1 else 8
        groups = self.groups[h]
        if not 0 < global_batch <= len(groups): raise ValueError("batch exceeds distinct mother groups")
        rng = np.random.default_rng([seed, step])
        selected = rng.choice(len(groups), size=global_batch, replace=False)
        return h, np.asarray([rng.choice(groups[i]) for i in selected], dtype=np.int64)

    def _key(self, row):
        from exwm_core.model.decoder import SampleKey
        w = self.windows
        return SampleKey(str(w["parent_id"][row]), 0, str(w["episode_uid"][row]) + "@" + str(int(self.frames["step_in_ep"][int(w["root_frame_idx"][row])])), "observed", 0, "D293_OSC", "world", (0, 1), "LIBERO_Spatial_v1")

    def records(self, h, k):
        from exwm_core.model import decoder as d
        from exwm_core.model.predictor_data import PhysicalRecords, _storage
        from exwm_core.model.predictor_supervision import EventTargets, TrajectoryFamily
        from exwm_core.model.predictor_v9 import CommandBatch
        k = np.asarray(k, dtype=np.int64)
        if h not in (2, 8) or k.ndim != 1 or len(k) == 0 or (k < 0).any() or (k >= len(self._pool_index)).any() or not (self._pool_index[k] == h).all():
            raise ValueError("Requested roots are outside the selected LIBERO horizon pool")
        w, fr = self.windows, self.frames; b = len(k); roots = w["root_frame_idx"][k].astype(np.int64)
        u = np.stack([fr["actions"][r:r+h] for r in roots]).astype("<f4")
        if (np.abs(u[..., :6]) > 1 + 1e-6).any(): raise ValueError("OSC arm command outside [-1,1]")
        u[..., 6] = np.where(u[..., 6] >= 0, 1., -1.)
        elapsed = torch.full((b, 1, h), 50_000_000, dtype=torch.int64)
        query = CommandBatch.from_ns(torch.from_numpy(u[:, None].copy()), elapsed, ("issued",) * b)
        observed = tuple(self._key(int(i)) for i in k)
        keys = []
        for step in range(1, h+1):
            keys.append(tuple(replace(key, branch="issued", horizon=step, command_digest=hashlib.sha256(np.ascontiguousarray(u[i, :step], dtype="<f4").tobytes()).hexdigest()) for i, key in enumerate(observed)))
        t = _storage(b, 1, h)
        for bi, root in enumerate(roots):
            frame_ids = root + np.arange(h+1)
            for ti, fi in enumerate(frame_ids):
                # Environment objects occupy source slots [0:5], with exact
                # per-object validity; unsupported slots remain unknown.
                count = int(fr["obj_valid"][fi].sum())
                if count:
                    t.position.values[bi,0,ti,:count] = torch.from_numpy(fr["obj_pos"][fi,:count].copy())
                    t.position.valid[bi,0,ti,:count] = True
                    t.rotation.values[bi,0,ti,:count] = torch.from_numpy(fr["obj_rot"][fi,:count].copy())
                    t.rotation.valid[bi,0,ti,:count] = True
                    t.velocity.values[bi,0,ti,:count] = torch.from_numpy(fr["obj_vel"][fi,:count].copy())
                    t.velocity.valid[bi,0,ti,:count] = True
                    t.omega.values[bi,0,ti,:count] = torch.from_numpy(fr["obj_omega"][fi,:count].copy())
                    t.omega.valid[bi,0,ti,:count] = True
                    t.trajectory_family[bi,:count] = int(TrajectoryFamily.ORIGIN)
                t.position.values[bi,0,ti,16] = torch.from_numpy(fr["tcp_pos"][fi].copy()); t.position.valid[bi,0,ti,16] = True
                t.rotation.values[bi,0,ti,16] = torch.from_numpy(fr["tcp_rot"][fi].copy()); t.rotation.valid[bi,0,ti,16] = True
                t.omega.values[bi,0,ti,16] = torch.from_numpy(fr["tcp_omega"][fi].copy()); t.omega.valid[bi,0,ti,16] = True
                world_f = fr["finger_pos"][fi]
                for j in range(2):
                    slot = 17+j
                    t.position.values[bi,0,ti,slot] = torch.from_numpy(world_f[j].copy()); t.position.valid[bi,0,ti,slot] = True
                    t.rotation.values[bi,0,ti,slot] = torch.from_numpy(fr["tcp_rot"][fi].copy()); t.rotation.valid[bi,0,ti,slot] = True
                    t.omega.values[bi,0,ti,slot] = torch.from_numpy(fr["tcp_omega"][fi].copy()); t.omega.valid[bi,0,ti,slot] = True
                if count:
                    rel = (fr["obj_pos"][fi,:count] - fr["tcp_pos"][fi]) @ fr["tcp_rot"][fi]
                    t.relative.values[bi,0,ti,:count] = torch.from_numpy(rel.copy()); t.relative.valid[bi,0,ti,:count] = True
                t.finger_gap.values[bi,0,ti,0] = float(np.linalg.norm(world_f[0]-world_f[1])); t.finger_gap.valid[bi,0,ti,0] = True
            t.trajectory_family[bi,16:19] = int(TrajectoryFamily.ORIGIN)
        # This offline replay explicitly has no defensible empty-grasp label.
        ev = np.zeros((b, 1, h, 6), np.float32); valid = np.zeros((b, 1, h, 6), np.bool_)
        for bi, root in enumerate(roots):
            for j in range(h):
                fi = root + j
                ev[bi,0,j] = fr["events"][fi]
                valid[bi,0,j] = fr["event_valid"][fi]
        event_label = d.Label(torch.from_numpy(ev), torch.from_numpy(valid))
        events = EventTargets("D293_V1", global_events=event_label, receipts=tuple(keys))
        return PhysicalRecords(observed, query, tuple(keys), torch.ones((b,1,h), dtype=torch.bool), t, events)

    @torch.no_grad()
    def batch(self, net, h, k, device, *, with_history=True):
        from exwm_core.bridge.routes import observed as observe
        from exwm_joint.data import FutureTeacher
        k = np.asarray(k, dtype=np.int64); records = self.records(h, k).to(device)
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

    def build_batch_manifest(self, seed, steps, global_batch, short_period=4):
        draws = []
        for step in range(steps):
            h, rows = self.draw(seed, step, global_batch, short_period)
            draws.append({"step": step, "horizon": h, "rows": rows.tolist()})
        return {"schema_version": SCHEMA_VERSION, "seed": seed, "steps": steps, "global_batch": global_batch, "short_period": short_period, "split": self.split, "draws": draws}

    @staticmethod
    def save_batch_manifest(path, manifest):
        from . import atomic_write_json
        atomic_write_json(path, manifest)

    @staticmethod
    def load_batch_manifest(path):
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if value.get("schema_version") != SCHEMA_VERSION: raise ValueError("Unknown batch manifest schema")
        return value
