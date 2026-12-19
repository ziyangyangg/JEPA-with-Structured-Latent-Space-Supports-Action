"""Generate fresh CPU Task 0 resets and audit them against training collections."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from . import leak_guard
from .leak_guard import ValLeakGuard

CORRECTIVE_DIR = Path(__file__).resolve().parent
DEFAULT_TASK = "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"


def _task0_train_states(guard: ValLeakGuard, source: Path) -> tuple[list[str], np.ndarray]:
    import h5py

    task0_parents = {str(row["parent_id"]) for row in guard.manifest.get("episodes", ())
                     if int(row.get("task_idx", -1)) == 0 and str(row["parent_id"]) in guard.train_parent_ids}
    parent_ids = sorted(task0_parents)
    if not parent_ids:
        raise ValueError("The manifest has no train_parent_ids")
    states = []
    parents = []
    with h5py.File(source, "r") as h5:
        for parent in parent_ids:
            demo = parent.rsplit("::", 1)[-1]
            if demo not in h5["data"]:
                continue
            states.append(np.asarray(h5["data"][demo]["states"][0], dtype="<f8"))
            parents.append(parent)
    if len(states) != 40:
        raise ValueError(f"Expected the 40 Task 0 train_40 resets, found {len(states)}")
    if len({state.shape for state in states}) != 1:
        raise ValueError("Task 0 training initial-state widths differ")
    return parents, np.stack(states)


def _collection_states(path: Path) -> tuple[list[str], np.ndarray]:
    """Read only reset states and parent IDs from accepted corrective collection episodes."""
    path = path.resolve(strict=True)
    episodes_dir = path / "episodes" if path.is_dir() else path.parent / "episodes"
    manifest = (path / "collection_manifest.json" if path.is_dir()
                else path.parent / "collection_manifest.json")
    saved = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    parents_by_file = saved.get("episode_parents", {})
    parents, states = [], []
    for episode in sorted(episodes_dir.glob("ep_*.npz")):
        with np.load(episode, allow_pickle=False) as data:
            if "init_state" not in data:
                raise ValueError(f"{episode} has no init_state")
            state = np.asarray(data["init_state"], dtype="<f8")
            parent = (str(data["parent_id"].item()) if "parent_id" in data
                      else str(parents_by_file.get(episode.name, "")))
        if state.ndim != 1 or len(state) < 2 or not np.isfinite(state).all():
            raise ValueError(f"{episode} contains an invalid initial state")
        if not parent:
            raise ValueError(f"{episode} has no auditable parent ID")
        parents.append(parent)
        states.append(state)
    if not states:
        raise ValueError(f"No ep_*.npz states found in {episodes_dir}")
    if len({state.shape for state in states}) != 1:
        raise ValueError(f"Initial-state widths differ in {path}")
    return parents, np.stack(states)


def audit_candidate(guard: ValLeakGuard, parent: str, state: np.ndarray, *,
                    train_states: np.ndarray, forbidden_parents: set[str],
                    forbidden_states: list[np.ndarray], min_distance: float = 1e-4) -> dict:
    report = guard.check_candidate(parent, state, min_state_l2=min_distance)
    if parent in forbidden_parents:
        raise ValueError(f"Training or excluded-collection parent overlap: {parent}")
    distances = np.linalg.norm(train_states[:, 1:] - state[None, 1:], axis=1)
    min_train = float(distances.min())
    if min_train < min_distance:
        raise ValueError(f"Near train_40 initial state: min L2={min_train:.9g}")
    excluded_min = None
    if forbidden_states:
        excluded = np.stack(forbidden_states)
        if any(s.shape != state.shape for s in forbidden_states):
            raise ValueError("Excluded collection state width differs from candidate")
        excluded_min = float(np.linalg.norm(excluded[:, 1:] - state[None, 1:], axis=1).min())
        if excluded_min < min_distance:
            raise ValueError(f"Near an excluded collection reset: min L2={excluded_min:.9g}")
    return {**report, "parent_id": parent, "min_train_state_l2": min_train,
            "min_excluded_state_l2": excluded_min}


def _make_env(libero_src: Path, bddl: Path):
    from .collect_cpu import _make_env

    return _make_env(libero_src, bddl)


def _task_bddl(libero_src: Path, task: dict) -> Path:
    from .collect_cpu import _bddl

    return _bddl(libero_src, task)


def generate(args) -> dict:
    dataset = Path(args.mvp_dataset).resolve(strict=True)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("tasks") or manifest["tasks"][0].get("task_uid") != DEFAULT_TASK:
        raise ValueError("The first manifest task must be the known Task 0 black-bowl task")
    source = Path(args.hdf5).resolve(strict=True) if args.hdf5 else Path(manifest["tasks"][0]["source"]).resolve(strict=True)
    guard = ValLeakGuard(dataset, source)
    train_parents, train_states = _task0_train_states(guard, source)
    forbidden_parents = set(train_parents) | set(guard.val_parent_ids)
    forbidden_states = [*guard.val_states, *train_states]
    excluded_reports = []
    for collection in args.exclude_collections:
        parents, states = _collection_states(collection)
        if guard.val_parent_ids.intersection(parents):
            raise ValueError(f"An excluded collection overlaps validation parents: {collection}")
        forbidden_parents.update(parents)
        forbidden_states.extend(states)
        excluded_reports.append({"path": str(Path(collection).resolve()), "episode_count": len(parents),
                                 "init_state_sha256s": [hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
                                                        for x in states]})
    libero_src = Path(args.libero_src).resolve(strict=True)
    task = manifest["tasks"][0]
    bddl = _task_bddl(libero_src, task)
    out = args.out.resolve()
    report_path = (args.report or out.with_suffix(".json")).resolve()
    if out == report_path:
        raise ValueError("NPZ and audit report destinations must be distinct")
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.seed < 0 or args.seed + args.num_resets >= 2**32:
        raise ValueError("The complete reset seed range must fit uint32")

    guard_passes = []
    states = []
    parents = []
    with tempfile.TemporaryDirectory(prefix=".ood-resets-", dir=CORRECTIVE_DIR) as temp:
        config = Path(temp) / "libero_config"
        config.mkdir()
        root = libero_src / "libero" / "libero"
        config_value = {"benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
                        "assets": str(root / "assets"), "init_states": str(root / "init_files"),
                        "datasets": str(root.parent / "datasets")}
        (config / "config.yaml").write_text(json.dumps(config_value), encoding="utf-8")
        os.environ["LIBERO_CONFIG_PATH"] = str(config)
        env = _make_env(libero_src, bddl)
        try:
            for i in range(args.num_resets):
                seed = args.seed + i
                env.seed(seed)
                env.reset()
                state = np.asarray(env.sim.get_state().flatten(), dtype="<f8").copy()
                parent = f"ood_random::{seed}"
                report = audit_candidate(guard, parent, state, train_states=train_states,
                                         forbidden_parents=forbidden_parents,
                                         forbidden_states=forbidden_states)
                # Newly sampled resets must also be distinct from one another.
                if states:
                    distance = np.linalg.norm(np.stack(states)[:, 1:] - state[None, 1:], axis=1)
                    if float(distance.min()) < 1e-4:
                        raise ValueError(f"Seed {seed} duplicates a preceding new reset")
                states.append(state)
                parents.append(parent)
                guard_passes.append({"seed": seed, **report})
        finally:
            env.close()
    matrix = np.stack(states).astype("<f8", copy=False)
    npz_temp = out.parent / f".{out.stem}.tmp.npz"
    try:
        np.savez_compressed(npz_temp, init_states=matrix,
                            parent_ids=np.asarray(parents, dtype="U"),
                            seeds=np.arange(args.seed, args.seed + args.num_resets, dtype=np.uint32),
                            task_uid=np.asarray(DEFAULT_TASK))
        os.replace(npz_temp, out)
    finally:
        npz_temp.unlink(missing_ok=True)
    audit = {
        "kind": "ood_task0_random_reset_audit", "count": len(states), "seed": args.seed,
        "seed_end_exclusive": args.seed + args.num_resets, "task_uid": DEFAULT_TASK,
        "dataset_manifest": str(dataset / "manifest.json"),
        "dataset_manifest_sha256": hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
        "train_parent_count": len(train_parents), "train_parent_ids": train_parents,
        "val_parent_count": len(guard.val_parent_ids), "validation_guard": "ValLeakGuard",
        "min_state_l2": 1e-4, "excluded_collections": excluded_reports,
        "all_ood_states_passed": True, "all_pairwise_new_reset_distances_ge_minimum": True,
        "resets": guard_passes, "npz_path": str(out),
        "npz_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    from .. import atomic_write_json

    atomic_write_json(report_path, audit)
    return audit


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mvp-dataset", type=Path, required=True)
    parser.add_argument("--hdf5", type=Path)
    parser.add_argument("--libero-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--num-resets", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2_000_000)
    parser.add_argument("--exclude-collections", nargs="*", type=Path, default=[])
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if not 1 <= args.num_resets <= 1000:
        parser.error("--num-resets must be in 1..1000")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        audit = generate(args)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps({k: v for k, v in audit.items() if k != "resets"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
