"""Generate physically simulated Task 0 corrective episodes on CPU."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

from .expert_controller import ExpertParams, Task0RecoveryExpert
from .leak_guard import ValLeakGuard, verify_collection_no_leak

FAMILIES = ("cold_start_idle", "missed_grasp_recovery", "place_drop_recovery")
OPEN_IDLE = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)


def _worker_threads():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"


def _bddl(libero_src: Path, task: dict) -> Path:
    folder = libero_src / "libero" / "libero" / "bddl_files" / "libero_spatial"
    uid = str(task.get("task_uid", "")); stem = Path(str(task["source"])).stem
    instruction = re.sub(r"[^a-z0-9]+", "_", str(task.get("instruction", "")).lower()).strip("_")
    matches = [p for p in folder.glob("*.bddl") if uid.lower() in p.stem.lower() or p.stem.lower() == stem.lower()
               or p.stem.lower() in stem.lower() or stem.lower() in p.stem.lower() or p.stem.lower() == instruction]
    if len(matches) == 1: return matches[0].resolve(strict=True)
    if str(task.get("task_uid", "")).endswith("0"):
        fallback = folder / "pick_the_akita_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl"
        if fallback.is_file(): return fallback.resolve()
        candidates = list(folder.glob("*black*bowl*plate*.bddl"))
        if len(candidates) == 1: return candidates[0].resolve()
    raise ValueError(f"Cannot uniquely resolve Task 0 BDDL in {folder}: {matches}")


def _make_env(libero_src: Path, bddl: Path):
    import sys
    sys.path.insert(0, str(libero_src.resolve(strict=True)))
    from libero.libero.envs.env_wrapper import ControlEnv
    return ControlEnv(bddl_file_name=str(bddl), has_renderer=False, has_offscreen_renderer=False,
                      use_camera_obs=False, control_freq=20)


def _flat_state(env):
    return np.asarray(env.sim.get_state().flatten(), dtype=np.float64).copy()


def _apply_state(env, state):
    setter = getattr(env, "set_init_state", None)
    flat = np.asarray(state, dtype=np.float64)
    if flat.ndim != 1 or not np.isfinite(flat).all(): raise ValueError("Expected finite flattened reset state")
    expected = np.asarray(env.sim.get_state().flatten()).shape
    if flat.shape != expected: raise ValueError(f"initial state shape {flat.shape} does not match environment {expected}")
    observation = None
    if setter is not None:
        try: observation = setter(flat)
        except (ValueError, AssertionError, TypeError, IndexError): pass
    if not isinstance(observation, dict):
        env.sim.set_state_from_flattened(flat)
        env.sim.forward()


def _step(env, action):
    a = np.asarray(action, dtype=np.float32)
    if a.shape != (7,) or not np.isfinite(a).all(): raise ValueError("Expert produced invalid 7D action")
    np.clip(a[:6], -1, 1, out=a[:6]); a[6] = 1.0 if a[6] >= 0 else -1.0
    result = env.step(a)
    return result


def _family_prelude(env, family, rng, expert, states, actions, phases):
    def issue(action, phase):
        actions.append(np.asarray(action, dtype=np.float32).copy()); phases.append(phase)
        _step(env, action); states.append(_flat_state(env))
        expert._last_jaw = float(action[6])
        expert._update_settled_height(expert._bowl_pos()[2], expert._finger_contacts())
    if family == "cold_start_idle":
        for _ in range(18): issue(OPEN_IDLE, "OPEN_IDLE")
        expert.sync_after_perturbation(force_retract=False)
        return
    # A perturbation is commanded through normal OSC actions, never by changing sim state.
    if family == "missed_grasp_recovery":
        bowl = expert._bowl_pos()
        if bowl[2] > .92:
            bowl[2] = expert._settled_bowl_z
        target = bowl + np.asarray(expert.params.rim_offset)
        theta = float(rng.uniform(-np.pi, np.pi)); radius = float(rng.uniform(.03, .065))
        target += [radius*np.cos(theta), radius*np.sin(theta), float(rng.uniform(-.01, .02))]
        n = int(rng.integers(20, 35))
        for i in range(n):
            jaw = 1 if i >= n - 8 else -1
            issue(expert._control(target, jaw), "MISSED_GRASP_PERTURB")
        expert.sync_after_perturbation(force_retract=True)
        return
    # Disturb an actual carry, with time left for recovery after the perturbation.
    plate = expert._plate_pos()
    deadline = expert.params.max_steps // 2
    while True:
        bowl = expert._bowl_pos()
        bowl_lift = bowl[2] - expert._settled_bowl_z
        near_plate = np.linalg.norm(bowl[:2] - plate[:2]) < .06
        if expert.phase == "TRANSFER" and (bowl_lift > .05 or (near_plate and bowl_lift >= .025)):
            break
        if len(actions) >= deadline or expert.phase in ("LOWER", "RELEASE", "DONE", "FAILED"):
            raise ValueError("place_drop_prelude: no lifted bowl in transfer")
        issue(expert.next_action(), "EXPERT_APPROACH_PLACE")

    mode = str(rng.choice(("hover_offset", "premature_drop")))
    if mode == "hover_offset" or near_plate:
        theta = float(rng.uniform(-np.pi, np.pi))
        radius = float(rng.uniform(.06, .08))
        target_xy = plate[:2] + radius * np.array([np.cos(theta), np.sin(theta)])
        height = max(plate[2] + .13, expert._settled_bowl_z + .14)
        for _ in range(int(rng.integers(12, 19))):
            offset = np.clip(expert._tcp_pos()[:2] - expert._bowl_pos()[:2], -.06, .06)
            issue(expert._control(np.r_[target_xy + offset, height], 1), "PLACE_DROP_DISTURB")
    if mode == "premature_drop":
        for _ in range(8):
            issue(OPEN_IDLE, "PLACE_DROP_DISTURB")
    expert.sync_after_perturbation(force_retract=(mode == "premature_drop"))


def _run_one(spec):
    _worker_threads()
    idx, family, source_kind, parent, init_state, cfg = spec
    env = None
    try:
        with tempfile.TemporaryDirectory(prefix="libero-cpu-config-") as td:
            os.environ["LIBERO_CONFIG_PATH"] = td
            source = Path(cfg["libero_src"]).resolve(strict=True)
            libero_root = source / "libero" / "libero"
            config = {"benchmark_root": str(libero_root), "bddl_files": str(libero_root / "bddl_files"),
                      "assets": str(libero_root / "assets"), "init_states": str(libero_root / "init_files"),
                      "datasets": str(libero_root.parent / "datasets")}
            (Path(td) / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
            env = _make_env(source, Path(cfg["bddl"]))
            env.seed(int(cfg["seed"]) + idx); env.reset()
            if init_state is not None: _apply_state(env, init_state)
            actual_init = _flat_state(env)
            cfg["guard"].check_candidate(parent, actual_init)
            rng = np.random.default_rng(int(cfg["seed"]) + 10007 * (idx + 1))
            params = ExpertParams(**cfg["params"])
            expert = Task0RecoveryExpert(env, params, rng)
            # Collector actions/states have equal T: each row stores the state at
            # action issue time; row zero is the reset state.
            states, actions, phases = [actual_init], [], []
            _family_prelude(env, family, rng, expert, states, actions, phases)
            recovery_start_step = len(actions)
            while len(actions) < params.max_steps and expert.phase not in ("DONE", "FAILED"):
                act = expert.next_action()
                actions.append(act); phases.append(expert.phase); _step(env, act); states.append(_flat_state(env))
            success = bool(env.check_success())
            # Keep state/action convention rectangular and preserve the terminal state.
            if len(states) == len(actions) + 1: actions.append(OPEN_IDLE.copy()); phases.append(expert.phase)
            arr = np.asarray(actions, np.float32)
            st = np.asarray(states[:len(arr)], np.float64)
            dt_err = float(np.max(np.abs(np.diff(np.asarray(states)[:, 0]) - .05))) if len(states) > 1 else float("inf")
            if not success: return {"idx": idx, "family": family, "source": source_kind, "accepted": False, "reason": expert.fail_reason or "not_success", "steps": len(arr), "retries": expert.retries}
            if len(arr) < 25 or not np.isfinite(arr).all() or np.any(np.abs(arr[:, :6]) > 1 + 1e-6) or not np.isin(arr[:, 6], (-1., 1.)).all() or dt_err >= 1e-5:
                return {"idx": idx, "family": family, "source": source_kind, "accepted": False, "reason": "acceptance_filter", "steps": len(arr), "retries": expert.retries}
            model_xml = env.sim.model.get_xml()
            return {"idx": idx, "family": family, "source": source_kind, "accepted": True,
                    "steps": int(len(arr)),
                    "states": st, "actions": arr, "phases": np.asarray(phases[:len(arr)], dtype="U24"),
                    "init_state": actual_init, "model_xml": str(model_xml), "dt_err": dt_err,
                    "retries": expert.retries, "diagnostics": expert.diagnostics(), "parent_id": parent,
                    "success": success, "recovery_start_step": recovery_start_step}
    except Exception as exc:
        return {"idx": idx, "family": family, "source": source_kind, "accepted": False,
                "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(), "steps": 0, "retries": 0}
    finally:
        if env is not None:
            try: env.close()
            except Exception: pass


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mvp-dataset", type=Path, required=True); p.add_argument("--hdf5", type=Path)
    p.add_argument("--libero-src", type=Path, required=True); p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--num-episodes", type=int, required=True); p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--families", default=",".join(FAMILIES))
    p.add_argument("--source-mix", type=float, default=.5, metavar="TRAIN_RATIO")
    p.add_argument("--max-steps", type=int, default=280); p.add_argument("--params-json", type=Path)
    return p


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.num_episodes < 1 or args.workers < 1 or args.max_steps < 25 or not 0 <= args.source_mix <= 1:
        raise SystemExit("num-episodes/workers/max-steps/source-mix out of range")
    families = [x.strip() for x in args.families.split(",") if x.strip()]
    if not families or set(families) - set(FAMILIES): raise SystemExit(f"families must be selected from {FAMILIES}")
    guard = ValLeakGuard(args.mvp_dataset, args.hdf5)
    source = args.hdf5.resolve(strict=True) if args.hdf5 else guard.source
    task = guard.manifest["tasks"][0]; bddl = _bddl(args.libero_src, task)
    params = json.loads(args.params_json.read_text(encoding="utf-8")) if args.params_json else {}
    params["max_steps"] = args.max_steps; ExpertParams(**params)
    train_parents = sorted(guard.train_parent_ids)
    if not train_parents and args.source_mix > 0: raise ValueError("manifest has no train parents")
    rng = np.random.default_rng(args.seed)
    with h5py.File(source, "r") as h5:
        train_rows = []
        for parent in train_parents:
            demo = parent.rsplit("::", 1)[-1]
            if demo in h5["data"]: train_rows.append((parent, np.asarray(h5["data"][demo]["states"][0], np.float64)))
    specs = []
    for i in range(args.num_episodes):
        family = families[i % len(families)]
        use_train = bool(train_rows) and rng.random() < args.source_mix
        if use_train:
            parent, state = train_rows[int(rng.integers(len(train_rows)))]; source_kind = "train_parent"
        else:
            parent, state, source_kind = f"new_random::{args.seed}::{i:05d}", None, "new_random"
        cfg = {"libero_src": str(args.libero_src.resolve()), "bddl": str(bddl), "seed": args.seed,
               "params": params, "guard": guard}
        specs.append((i, family, source_kind, parent, state, cfg))
    args.out_dir.mkdir(parents=True, exist_ok=True); (args.out_dir / "episodes").mkdir(exist_ok=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool: results = pool.map(_run_one, specs)
    counters = defaultdict(Counter); failures = Counter(); steps = []; retries = []
    for row in results:
        key = f"{row['family']}|{row['source']}"; counters[key]["attempted"] += 1
        if row["accepted"]:
            idx = row["idx"]; np.savez_compressed(args.out_dir / "episodes" / f"ep_{idx:05d}.npz",
                states=row["states"], actions=row["actions"], phases=row["phases"], init_state=row["init_state"],
                model_xml=np.asarray(row["model_xml"]), parent_id=np.asarray(row["parent_id"]),
                family=np.asarray(row["family"]), source=np.asarray(row["source"]),
                success=np.asarray(row["success"]), recovery_start_step=np.asarray(row["recovery_start_step"]))
            counters[key]["accepted"] += 1; steps.append(row["steps"]); retries.append(row["retries"])
        else: failures[row["reason"]] += 1
    audit = verify_collection_no_leak(args.out_dir, args.mvp_dataset, args.hdf5)
    manifest = {"kind": "corrective_libero_task0", "seed": args.seed, "attempted": len(results),
                "accepted": sum(1 for r in results if r["accepted"]),
                "by_family_source": {k: dict(v) for k, v in counters.items()},
                "failure_reasons": dict(failures), "steps": {"mean": float(np.mean(steps)) if steps else None,
                    "min": min(steps) if steps else None, "max": max(steps) if steps else None},
                "retries": {"mean": float(np.mean(retries)) if retries else None, "total": int(sum(retries))},
                "val_leak_guard": audit, "expert_params": params,
                "episode_parents": {f"ep_{r['idx']:05d}.npz": r.get("parent_id", "") for r in results if r["accepted"]},
                "episode_meta": {f"ep_{r['idx']:05d}.npz": {"family": r["family"], "source": r["source"]} for r in results if r["accepted"]},
                "recovery_start_step": {f"ep_{r['idx']:05d}.npz": r.get("recovery_start_step", 0) for r in results if r["accepted"]},
                "episode_diagnostics": {f"ep_{r['idx']:05d}.npz": r.get("diagnostics", {}) for r in results if r["accepted"]}}
    (args.out_dir / "collection_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("attempted", "accepted", "by_family_source", "failure_reasons", "val_leak_guard")}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
