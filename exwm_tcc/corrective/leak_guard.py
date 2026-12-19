"""Strict initial-state and parent-group validation for corrective data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


def _sha(state: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(state, dtype="<f8").tobytes()).hexdigest()


def _task0_source(manifest: dict, override: Path | None) -> Path:
    if override is not None:
        return Path(override).resolve(strict=True)
    tasks = manifest.get("tasks", [])
    if not tasks or "source" not in tasks[0]:
        raise ValueError("manifest has no Task 0 HDF5 source")
    return Path(tasks[0]["source"]).expanduser().resolve(strict=True)


class ValLeakGuard:
    """Reject validation parents and states too close to any Task 0 val reset."""

    def __init__(self, mvp_dataset_dir: Path, hdf5_path: Path | None = None):
        self.dataset_dir = Path(mvp_dataset_dir).resolve(strict=True)
        self.manifest = json.loads((self.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
        self.val_parent_ids = set(map(str, self.manifest.get("val_parent_ids", ())))
        self.train_parent_ids = set(map(str, self.manifest.get("train_parent_ids", ())))
        if not self.val_parent_ids:
            raise ValueError("manifest contains no val_parent_ids")
        self.source = _task0_source(self.manifest, hdf5_path)
        val_demos = {str(x["parent_id"]).rsplit("::", 1)[-1]
                     for x in self.manifest.get("episodes", ())
                     if int(x.get("task_idx", -1)) == 0 and str(x.get("parent_id")) in self.val_parent_ids}
        self.val_states: list[np.ndarray] = []
        self.val_parent_by_state: list[str] = []
        with h5py.File(self.source, "r") as h5:
            data = h5["data"]
            # Manifest episode ordering is authoritative; support the common val_10
            # manifest and fall back to its Task 0 validation parents.
            if not val_demos:
                val_demos = {p.rsplit("::", 1)[-1] for p in self.val_parent_ids}
            for demo in sorted(val_demos):
                if demo not in data:
                    continue
                state = np.asarray(data[demo]["states"][0], dtype=np.float64)
                if state.ndim != 1 or not np.isfinite(state).all():
                    raise ValueError(f"Invalid initial state in {demo}")
                self.val_states.append(state.copy())
                self.val_parent_by_state.append(next((p for p in self.val_parent_ids if p.endswith("::" + demo)), demo))
        if not self.val_states:
            raise ValueError("No Task 0 validation initial states found in source HDF5")
        widths = {len(x) for x in self.val_states}
        if len(widths) != 1:
            raise ValueError("Validation initial states have inconsistent widths")
        self.val_init_sha256s = {_sha(s) for s in self.val_states}
        self.val_init_states = np.stack(self.val_states).astype(np.float64, copy=False)
        self.bowl_plate_qpos: list[dict] = self._extract_goal_qpos()

    def _extract_goal_qpos(self) -> list[dict]:
        """Return named bowl/plate free-joint qpos when MuJoCo is available."""
        out = [{"bowl": None, "plate": None} for _ in self.val_states]
        try:
            import mujoco
            with h5py.File(self.source, "r") as h5:
                for i, demo in enumerate(sorted({p.rsplit("::", 1)[-1] for p in self.val_parent_ids})):
                    if demo not in h5["data"] or i >= len(out):
                        continue
                    xml = h5["data"][demo].attrs.get("model_file")
                    if isinstance(xml, bytes): xml = xml.decode("utf-8")
                    if not xml: continue
                    model = mujoco.MjModel.from_xml_string(str(xml))
                    state = self.val_states[i]
                    for j in range(model.njnt):
                        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[j])) or ""
                        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE: continue
                        adr = int(model.jnt_qposadr[j]); key = "bowl" if "bowl" in body else "plate" if "plate" in body else None
                        if key: out[i][key] = state[1 + adr:1 + adr + 7].copy()
        except (ImportError, ValueError, RuntimeError):
            pass
        return out

    def check_candidate(self, parent_id: str, init_state: np.ndarray, *, min_state_l2: float = 1e-4) -> dict:
        if str(parent_id) in self.val_parent_ids:
            raise ValueError(f"validation parent leakage: {parent_id}")
        state = np.asarray(init_state, dtype=np.float64)
        if state.ndim != 1 or not np.isfinite(state).all() or state.size < 2:
            raise ValueError("init_state must be a finite flat MuJoCo state")
        digest = _sha(state)
        if digest in self.val_init_sha256s:
            raise ValueError("exact validation initial-state leakage")
        if state.shape != self.val_init_states[0].shape:
            raise ValueError(f"candidate state width {state.size} does not match validation state width {self.val_init_states.shape[1]}")
        distances = np.linalg.norm(self.val_init_states[:, 1:] - state[None, 1:], axis=1)
        minimum = float(distances.min())
        if minimum < min_state_l2:
            raise ValueError(f"near validation initial-state leakage: min L2={minimum:.9g} < {min_state_l2}")
        return {"ok": True, "init_state_sha256": digest, "min_val_state_l2": minimum}


def verify_collection_no_leak(collection_dir: Path, mvp_dataset_dir: Path, hdf5_path: Path | None = None) -> dict:
    root = Path(collection_dir)
    guard = ValLeakGuard(mvp_dataset_dir, hdf5_path)
    manifest_path = root / "collection_manifest.json"
    saved = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    rows = []
    for path in sorted((root / "episodes").glob("ep_*.npz")):
        with np.load(path, allow_pickle=False) as episode:
            parent = str(episode["parent_id"].item()) if "parent_id" in episode else str(saved.get("episode_parents", {}).get(path.name, ""))
            report = guard.check_candidate(parent, episode["init_state"])
            rows.append((report["min_val_state_l2"], report["init_state_sha256"]))
    min_dist = min((x[0] for x in rows), default=float("inf"))
    return {"parent_intersection_empty": True,
            "init_state_overlap_count": 0,
            "min_val_state_l2": min_dist if np.isfinite(min_dist) else None,
            "episode_count": len(rows)}
