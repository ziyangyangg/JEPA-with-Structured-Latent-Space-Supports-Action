"""Collect deterministic, CPU-only LIBERO H2 OSC counterfactual pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import types

import numpy as np

from . import atomic_write_json, sha256_file
from .fd_data import (
    CORE_SLOTS, FD_SCHEMA, FINGER_BODIES, SLOT_NAMES, STRATA, command_pairs,
    legal_windows, load_npz, nominal_commands, TCP_SITE,
)


def rollout_clean(env, robot, s0, acts):
    """Restore MuJoCo and the OSC/gripper state before issuing a fresh branch."""
    import mujoco

    sim = env.env.sim
    mujoco.mj_resetData(sim.model._model, sim.data._data)
    sim.set_state_from_flattened(s0)
    sim.forward()
    robot.recent_qpos.push(robot._joint_positions)
    robot.controller.update(force=True)
    robot.controller.reset_goal()
    if hasattr(robot.gripper, "current_action"):
        robot.gripper.current_action = np.zeros(robot.gripper.dof)
    env.env.cur_time = 0
    env.env.timestep = 0
    env.env.done = False
    for action in acts:
        env.step(action.copy())
    # Match the replay's mj_forward at the stored boundary, including site
    # coordinates and constraint forces for the final qpos/qvel.
    sim.forward()
    return sim.get_state().flatten(), sim.data.xpos.copy()


def _env(libero_src, config_dir, bddl):
    os.environ["MUJOCO_GL"] = "disable"
    os.environ["LIBERO_CONFIG_PATH"] = config_dir
    sys.modules["cv2"] = types.ModuleType("cv2")
    egl = types.ModuleType("robosuite.renderers.context.egl_context")
    egl.EGLGLContext = None
    sys.modules[egl.__name__] = egl
    if libero_src not in sys.path:
        sys.path.insert(0, libero_src)
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(bddl_file_name=bddl, has_renderer=False,
                     has_offscreen_renderer=False, use_camera_obs=False, control_freq=20)
    try:
        env.reset()
    except BaseException:
        env.close()
        raise
    return env


def _strata(frames, threshold, motion_m):
    active = np.logical_or.reduce([frames[key] > threshold
                                  for key in ("raw_fn_left", "raw_fn_right", "raw_fn_plate")])
    same_episode = frames["episode_idx"]
    next_contact = np.zeros_like(active)
    for offset in range(1, 5):
        next_contact[:-offset] |= active[offset:] & (same_episode[:-offset] == same_episode[offset:])
    xyz = np.concatenate((frames["obj_pos"], frames["tcp_pos"][:, None], frames["finger_pos"]), axis=1)
    valid = frames["obj_valid"][1:] & frames["obj_valid"][:-1]
    move = np.linalg.norm(np.diff(xyz, axis=0), axis=-1)
    move[:, :5] *= valid
    moving = np.r_[(move.max(axis=1) > motion_m) & (same_episode[1:] == same_episode[:-1]), False]
    return np.select((active, next_contact, moving), STRATA[:3], default=STRATA[3]), xyz


def _balanced(rows, parents, rng):
    """Shuffle within mother groups, then take one frame per group per pass."""
    groups = defaultdict(list)
    for row in rows:
        groups[parents[int(row)]].append(int(row))
    pending = [list(rng.permutation(group)) for group in groups.values()]
    while pending:
        for i in rng.permutation(len(pending)):
            yield pending[i].pop()
        pending = [group for group in pending if group]


def _sample(legal, frames, windows, strata, counts, seed):
    roots = np.asarray(sorted(legal), dtype=np.int64)
    parents = {f: str(windows["parent_id"][row]) for f, row in legal.items()}
    selected = []
    for split, count in enumerate(counts):
        pool = roots[frames["split"][roots] == split]
        if len(pool) < count:
            raise ValueError(f"Fold {split} has {len(pool)} legal roots, requested {count}")
        rng = np.random.default_rng([seed, split])
        quota = count * np.array([.4, .3, .2, .1])
        take = quota.astype(int)
        take[np.argsort(-(quota - take), kind="stable")[:count - int(take.sum())]] += 1
        chosen = []
        for name, size in zip(STRATA, take, strict=True):
            bucket = pool[strata[pool] == name]
            chosen.extend(islice(_balanced(bucket, parents, rng), int(size)))
        if len(chosen) < count:
            remaining = np.setdiff1d(pool, chosen, assume_unique=True)
            chosen.extend(islice(_balanced(remaining, parents, rng), count - len(chosen)))
        selected.extend(chosen)
    return np.asarray(selected, dtype=np.int64)


class Tracking:
    def __init__(self, sim, names, force_n):
        import mujoco

        self.mj = mujoco
        self.model, self.data = sim.model._model, sim.data._data
        self.force_n = force_n
        self.site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                    for name in (*names, *FINGER_BODIES)]
        if self.site < 0 or min(body_ids) < 0 or len(body_ids) != len(set(body_ids)):
            raise ValueError("ControlEnv does not contain the replay's TCP, fingers and selected bodies")
        self.objects = body_ids[:-2]
        self.fingers = body_ids[-2:]
        self.robot = set(self.fingers)
        for name in ("robot0_right_hand", "gripper0_right_gripper", "gripper0_eef"):
            self.robot.add(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))

    def positions(self):
        xyz = np.zeros((8, 3), dtype=np.float64)
        xyz[:len(self.objects)] = self.data.xpos[self.objects]
        xyz[5] = self.data.site_xpos[self.site]
        xyz[6:] = self.data.xpos[self.fingers]
        return xyz

    def contacts(self):
        """Force-gated body pairs for selected object/gripper or object/object contacts."""
        mode = set()
        force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if min(c.geom1, c.geom2) < 0:
                continue
            a, b = (int(self.model.geom_bodyid[g]) for g in (c.geom1, c.geom2))
            if not ((a in self.objects and (b in self.objects or b in self.robot))
                    or (b in self.objects and a in self.robot)):
                continue
            self.mj.mj_contactForce(self.model, self.data, i, force)
            if force[0] > self.force_n:
                mode.add(tuple(sorted((a, b))))
        return mode


def _repeat_check(env, robot, snapshot, nominal, tracking):
    first, x1 = rollout_clean(env, robot, snapshot, nominal)
    tcp1, mode1 = tracking.positions(), tracking.contacts()
    rng = np.random.default_rng(41)
    for _ in range(8):
        action = rng.choice([-1., 1.], size=7)
        env.step(action)
    second, x2 = rollout_clean(env, robot, snapshot, nominal)
    errors = {
        "state_max_abs": float(np.max(np.abs(first - second))),
        "xpos_max_abs_m": float(np.max(np.abs(x1 - x2))),
        "tracked_max_abs_m": float(np.max(np.abs(tcp1 - tracking.positions()))),
    }
    maximum = float(np.max(list(errors.values())))
    if not (maximum < 1e-10 and mode1 == tracking.contacts()):
        raise AssertionError(f"Contaminated H2 repeat failed: {errors}")
    return {"repeat_max_err": maximum, **errors}


def _episode(job, *, probe=False):
    import h5py

    with h5py.File(job["source"], "r") as stream:
        demo = stream["data"][job["demo"]]
        states = np.asarray(demo["states"], dtype=np.float64)
        raw_actions = np.asarray(demo["actions"], dtype=np.float32)
    raw_actions[:, 6] = np.where(raw_actions[:, 6] >= 0, 1., -1.)
    if len(raw_actions) != job["frames"] + 1 or len(states) < job["frames"] + 1:
        raise ValueError("HDF5 episode length differs from replay")
    env = _env(job["libero_src"], job["config_dir"], job["bddl"])
    try:
        robot = env.env.robots[0]
        sim = env.env.sim
        tracking = Tracking(sim, job["objects"], job["force_n"])
        if states.shape[1] != 1 + sim.model._model.nq + sim.model._model.nv:
            raise ValueError("HDF5 state width differs from ControlEnv")
        out = []
        for sample in job["samples"]:
            index, step, nominal, xyz, valid, time_ns = sample
            snapshot, target = states[step + 1], states[step + 3]
            if (not np.array_equal(nominal, raw_actions[step + 1:step + 3])
                    or not np.array_equal(np.rint(states[step + 1:step + 4, 0] * 1e9).astype(np.int64), time_ns)):
                raise ValueError("HDF5 state/action offset differs from replay")
            rollout_clean(env, robot, snapshot, ())
            root_error = float(np.max(np.abs(tracking.positions()[valid] - xyz[0, valid])))
            if not root_error < 2e-6:
                raise ValueError(f"Tracker and replay differ at root frame: {root_error:.6g} m")
            if probe:
                return _repeat_check(env, robot, snapshot, nominal, tracking)
            end, _ = rollout_clean(env, robot, snapshot, nominal)
            nominal_xyz = tracking.positions()
            nq = sim.model._model.nq
            error = {
                "state_max_abs": float(np.max(np.abs(end - target))),
                "qpos_max_abs": float(np.max(np.abs(end[1:1 + nq] - target[1:1 + nq]))),
                "arm_qpos_max_abs_rad": float(np.max(np.abs(end[1:8] - target[1:8]))),
                "tracked_max_l2_mm": float(np.linalg.norm(nominal_xyz[valid] - xyz[1, valid], axis=-1).max() * 1000),
            }
            u_plus, u_minus = command_pairs(nominal, job["eps_trans"], job["eps_rot"])
            pos_plus, pos_minus = np.empty((7, 8, 3)), np.empty((7, 8, 3))
            contact_same = np.empty(7, dtype=bool)
            for axis in range(7):
                rollout_clean(env, robot, snapshot, u_plus[axis])
                pos_plus[axis], plus_mode = tracking.positions(), tracking.contacts()
                rollout_clean(env, robot, snapshot, u_minus[axis])
                pos_minus[axis] = tracking.positions()
                contact_same[axis] = plus_mode == tracking.contacts()
            if not all(np.isfinite(a).all() for a in (end, pos_plus, pos_minus, list(error.values()))):
                raise FloatingPointError("Nonfinite nominal or counterfactual rollout")
            out.append((index, u_plus, u_minus, pos_plus, pos_minus, contact_same, error))
        return out
    finally:
        env.close()


def _raw_sources(manifest, folder):
    result = {}
    for entry in manifest["sources"]:
        name = Path(entry["path"].replace("\\", "/")).name
        source = folder / name
        if name in result or source.stat().st_size != entry["bytes"] or sha256_file(source) != entry["sha256"]:
            raise ValueError(f"LIBERO source SHA-256, size or filename mismatch: {name}")
        result[name] = source.resolve()
    return result


def _jobs(a, manifest, frames, roots, xyz, slot_valid, config_dir, libero_root):
    sources = _raw_sources(manifest, Path(a.hdf5_dir))
    jobs = {}
    for index, frame in enumerate(roots):
        ei = int(frames["episode_idx"][frame])
        ep = manifest["episodes"][ei]
        uid = ep["episode_uid"]
        _, filename, demo = uid.rsplit("::", 2)
        source = sources[filename]
        names = manifest["object_selection"][uid]["selected"]
        if len(names) > 5 or not np.array_equal(slot_valid[index, :5], np.arange(5) < len(names)):
            raise ValueError("object_selection differs from frames.obj_valid")
        if ei not in jobs:
            stem = source.stem.removesuffix("_demo")
            bddl = (Path(a.bddl).resolve(strict=True) if a.bddl
                    else (libero_root / "bddl_files" / "libero_spatial" / f"{stem}.bddl").resolve(strict=True))
            if bddl.stem.casefold() != stem.casefold():
                raise ValueError("BDDL filename does not match the HDF5 task")
            jobs[ei] = dict(
                source=str(source), demo=demo, frames=ep["frames"], objects=tuple(names),
                libero_src=str(Path(a.libero_src).resolve()), config_dir=config_dir, bddl=str(bddl),
                force_n=manifest["config"]["fn_thresh_n"], eps_trans=a.eps_trans,
                eps_rot=a.eps_rot, samples=[],
            )
        jobs[ei]["samples"].append((index, int(frames["step_in_ep"][frame]),
                                    nominal_commands(frames, frame), xyz[[frame, frame + 2]],
                                    slot_valid[index], frames["time_ns"][frame:frame + 3]))
    return list(jobs.values())


def collect(a):
    ds = Path(a.dataset)
    manifest_path = ds / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in ("frames.npz", "windows.npz"):
        if sha256_file(ds / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Dataset SHA-256 mismatch: {name}")
    frames, windows = load_npz(ds / "frames.npz"), load_npz(ds / "windows.npz")
    legal = legal_windows(manifest, frames, windows)
    strata, xyz = _strata(frames, manifest["config"]["fn_thresh_n"], a.motion_mm / 1000)
    roots = _sample(legal, frames, windows, strata, (a.n_train, a.n_val), a.seed)
    rows = np.array([legal[f] for f in roots], dtype=np.int64)
    slot_valid = np.concatenate((frames["obj_valid"][roots], np.ones((len(roots), 3), dtype=bool)), axis=1)
    libero_root = (Path(a.libero_src) / "libero" / "libero").resolve(strict=True)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    with tempfile.TemporaryDirectory(prefix="libero-fd-") as tmp:
        # JSON is a YAML subset. Keep LIBERO's configuration outside the checkout.
        config = dict(benchmark_root=str(libero_root), datasets=str(libero_root.parent.parent / "datasets"))
        config.update({name: str(libero_root / name) for name in ("bddl_files", "init_states", "assets")})
        (Path(tmp) / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        jobs = _jobs(a, manifest, frames, roots, xyz, slot_valid, tmp, libero_root)
        repeat = _episode({**jobs[0], "samples": jobs[0]["samples"][:1]}, probe=True)
        print(json.dumps({"probe_root_frame_idx": int(roots[0]), **repeat}), flush=True)
        if a.workers == 1:
            batches = [_episode(job) for job in jobs]
        else:
            with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as pool:
                batches = list(pool.map(_episode, jobs))
    results = sorted((entry for batch in batches for entry in batch), key=lambda entry: entry[0])
    indices, plus, minus, p_plus, p_minus, same, errors = zip(*results, strict=True)
    if indices != tuple(range(len(roots))):
        raise RuntimeError("Incomplete FD collection")
    split, parent = windows["split"][rows], windows["parent_id"][rows]
    if set(parent[split == 0]) & set(parent[split == 1]):
        raise AssertionError("Mother-group leakage in FD collection")
    data = dict(root_frame_idx=roots, split=split, parent_id=parent, stratum=strata[roots],
                contact_active=strata[roots] == STRATA[0], u_nom=nominal_commands(frames, roots),
                u_plus=np.stack(plus), u_minus=np.stack(minus), pos_plus=np.stack(p_plus),
                pos_minus=np.stack(p_minus), slot_valid=slot_valid, contact_same=np.stack(same))
    data.update({f"nominal_{key}": np.array([entry[key] for entry in errors]) for key in errors[0]})
    delta = (data["pos_plus"] - data["pos_minus"]) * slot_valid[:, None, :, None]
    magnitude = np.linalg.norm(delta.reshape(len(roots), 7, -1), axis=-1) * 1000
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, prefix=".fd-", suffix=".npz", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        np.savez_compressed(tmp, **data)
        digest = sha256_file(tmp)
        os.replace(tmp, out / "fd_pairs.npz")
    finally:
        tmp.unlink(missing_ok=True)
    output = {
        "schema_version": FD_SCHEMA, "dataset_manifest_sha256": sha256_file(manifest_path),
        "fd_pairs_sha256": digest, "parent_intersection_empty": True, "seed": a.seed,
        "eps_trans": a.eps_trans, "eps_rot": a.eps_rot, "horizon": 2,
        "position_units": "m", "reference_frame": "world", "slot_names": list(SLOT_NAMES),
        "teacher_slots": list(CORE_SLOTS), "repeat_max_err": repeat["repeat_max_err"],
        "repeat_check": {"root_frame_idx": int(roots[0]), **repeat},
        "motion_threshold_mm": a.motion_mm, "contact_force_threshold_n": manifest["config"]["fn_thresh_n"],
        "contact_active_definition": "root boundary raw_fn_left/right/plate above threshold",
        "contact_same_definition": "equal H2 force-gated tracked object/gripper or tracked object/object body-pair sets",
        "axis_mean_delta_l2_mm": magnitude.mean(axis=0).tolist(),
        "axis_contact_same_count": data["contact_same"].sum(axis=0).tolist(),
        "nominal_rollout_error": {key: {"mean": float(data[f"nominal_{key}"].mean()),
                                        "max": float(data[f"nominal_{key}"].max())} for key in errors[0]},
        "folds": {name: {"roots": int((split == i).sum()), "parents": len(set(parent[split == i])),
                         "strata": {s: int(((split == i) & (strata[roots] == s)).sum()) for s in STRATA}}
                  for i, name in enumerate(("train", "val"))},
    }
    atomic_write_json(out / "manifest.json", output)
    return output


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--libero-src", required=True, help="LIBERO checkout containing libero/libero")
    p.add_argument("--hdf5-dir", required=True, help="directory with the dataset's original HDF5 files")
    p.add_argument("--bddl", help="override BDDL for a single-task export; otherwise inferred per source task")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-train", type=int, default=320)
    p.add_argument("--n-val", type=int, default=80)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--eps-trans", type=float, default=.15)
    p.add_argument("--eps-rot", type=float, default=.25)
    p.add_argument("--motion-mm", type=float, default=.5, help="one-tick max tracked displacement for moving stratum")
    return p


def main():
    p = parser()
    a = p.parse_args()
    if (min(a.workers, a.n_train, a.n_val) < 1 or a.seed < 0
            or not (np.isfinite(a.motion_mm) and a.motion_mm > 0)
            or not (0 < a.eps_trans <= 1 and 0 < a.eps_rot <= 1)):
        p.error("Invalid sampling, motion threshold or perturbation settings")
    print(json.dumps(collect(a), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
