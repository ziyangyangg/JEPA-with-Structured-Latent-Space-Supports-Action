"""Cache EGL RGB and append accepted Task 0 corrections to the LIBERO MVP.

Run --render-only with the LIBERO simulator Python on the assigned GPU, then
--package with a Python that has MuJoCo. With --skip-torch-verify, verify both
LiberoDataset folds separately in the PyTorch environment. The package consumes cached
RGB and can be rebuilt with a different selection without opening EGL.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from .. import SCHEMA_VERSION, atomic_write_json, sha256_file
from ..libero_sim_worker import CAMERA_SIZE, LIBERO_SRC, Simulator, _bddl_path, _upright
from ..replay_libero import DT_NS, IMAGE_SIZE, _replay_episode
from .collect_cpu import FAMILIES
from .leak_guard import ValLeakGuard

ALL_FAMILIES = (*FAMILIES, "policy_failure_recovery")
GRAPHICS = Path(os.environ.get("EXWM_GRAPHICS") or
                Path(__file__).resolve().parents[3] / ".tools/contactworld-sim/graphics")
OBJECT_SLOTS = ["akita_black_bowl_1_main", "akita_black_bowl_2_main", "cookies_1_main",
                "glazed_rim_porcelain_ramekin_1_main", "plate_1_main"]
VIEWS = (("agentview_image", "agentview_rgb"),
         ("robot0_eye_in_hand_image", "robot0_eye_in_hand_rgb", "eye_in_hand_rgb"))
RGB_SHAPE = (2, 3, IMAGE_SIZE, IMAGE_SIZE)
DATA_FILES = ("rgb.npy", "frames.npz", "windows.npz")


@dataclass(frozen=True)
class Episode:
    path: Path
    parent: str
    family: str
    source: str
    seed: int | None
    recovery_start: int
    n: int

    @property
    def cache(self):
        return self.path.parent.parent / "rgb_cache" / f"{self.path.stem}.npy"


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _legacy_family(data):
    if "phases" in data:
        markers = ("OPEN_IDLE", "MISSED_GRASP_PERTURB", "PLACE_DROP_DISTURB", "POLICY_FAIL_PREFIX")
        phases = set(data["phases"])
        for family, marker in zip(ALL_FAMILIES, markers, strict=True):
            if marker in phases:
                return family
    return ""


def _selected_episodes(args):
    families = set(args.families or ALL_FAMILIES)
    seen = set()
    selected = []
    for folder in dict.fromkeys(p.resolve(strict=True) for p in args.corrective_dirs):
        path = folder / "collection_manifest.json"
        manifest = _read_json(path) if path.is_file() else {}
        episode_dir = (folder / "episodes").resolve(strict=True)
        for path in sorted(episode_dir.glob("ep_*.npz")):
            path = path.resolve(strict=True)
            if path in seen:
                continue
            seen.add(path)
            meta = manifest.get("episode_meta", {}).get(path.name, {})
            with np.load(path, allow_pickle=False) as data:
                if not bool(data["success"].item()):
                    continue
                parent = str(data["parent_id"].item() if "parent_id" in data else
                             manifest.get("episode_parents", {}).get(path.name, ""))
                family = str(data["family"].item() if "family" in data else
                             meta.get("family") or _legacy_family(data))
                source = str(data["source"].item() if "source" in data else meta.get("source") or
                             ("new_random" if parent.startswith("new_random::") else "train_parent"))
                match = re.fullmatch(r"new_random::(\d+)::\d+", parent)
                seed = manifest.get("seed", int(match[1]) if match else None)
                if args.corrective_seed is not None and seed != args.corrective_seed:
                    continue
                if family not in ALL_FAMILIES or not parent or not source:
                    raise ValueError(f"{path}: missing or invalid corrective episode metadata")
                if family not in families:
                    continue
                recovery = int(data["recovery_start_step"].item() if "recovery_start_step" in data else
                               manifest.get("recovery_start_step", {}).get(path.name, -1))
                n = len(data["actions"]) - 1
                if n < 20 or not 0 <= recovery <= n:
                    raise ValueError(f"{path}: invalid episode length or recovery_start_step")
                selected.append(Episode(path, parent, family, source, seed, recovery, n))
    return selected[:args.max_corrective]


def _payload(episode):
    with np.load(episode.path, allow_pickle=False) as data:
        states = np.asarray(data["states"], dtype=np.float64)
        actions = data["actions"]
        init = np.asarray(data["init_state"], dtype=np.float64)
        xml = data["model_xml"].item()
    n = episode.n
    if (states.ndim != 2 or states.shape[0] != n + 1 or states.shape[1] < 10 or
            not np.isfinite(states).all() or not np.array_equal(init, states[0])):
        raise ValueError(f"{episode.path}: invalid flattened states or reset state mismatch")
    if (actions.shape != (n + 1, 7) or not np.isfinite(actions).all() or
            np.any(np.abs(actions[:, :6]) > 1) or not np.isin(actions[:, 6], (-1, 1)).all()):
        raise ValueError(f"{episode.path}: invalid OSC actions")
    if np.max(np.abs(np.diff(states[:, 0]) - DT_NS / 1e9)) >= 1e-5:
        raise ValueError(f"{episode.path}: simulator state clock is not 20 Hz")
    return states, actions.astype(np.float32, copy=False), init, xml


def _load_cache(episode):
    path = episode.cache
    if not path.is_file() or path.stat().st_mtime_ns < episode.path.stat().st_mtime_ns:
        raise ValueError(f"{path}: missing or stale RGB cache, run --render-only")
    rgb = np.load(path, mmap_mode="r", allow_pickle=False)
    if rgb.shape != (episode.n, *RGB_SHAPE) or rgb.dtype != np.uint8:
        raise ValueError(f"{path}: RGB cache must be uint8 {(episode.n, *RGB_SHAPE)}")
    return rgb


def _egl_env(graphics):
    env = os.environ.copy()
    mask = env.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", mask):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the assigned GPU index or comma-separated indices")
    if env.get("MUJOCO_EGL_DEVICE_ID") not in (None, *mask.split(",")):
        raise ValueError("MUJOCO_EGL_DEVICE_ID must be in CUDA_VISIBLE_DEVICES")
    graphics = graphics.resolve()
    env["MUJOCO_GL"] = "egl"
    env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(graphics / "nvidia_egl_icd.json")
    library = str(graphics / "libroot/usr/lib/x86_64-linux-gnu")
    inherited = env.get("LD_LIBRARY_PATH", "")
    if inherited.split(":", 1)[0] != library:
        env["LD_LIBRARY_PATH"] = f"{library}:{inherited}" if inherited else library
    return env


def _asset_roots(args):
    robosuite = args.robosuite_assets
    if robosuite is None:
        spec = importlib.util.find_spec("robosuite")
        if spec and spec.origin:
            robosuite = Path(spec.origin).parent / "models" / "assets"
    libero = args.libero_src.resolve() / "libero" / "libero" / "assets"
    return {"robosuite/models/assets/": robosuite, "libero/libero/assets/": libero,
            "libero/assets/": libero}


def _model_xml(xml, roots, *, physics):
    """Resolve recorded asset paths on this host, preserving visual XML for EGL."""
    root = ET.fromstring(xml)
    compiler = root.find("compiler")
    base = compiler.attrib if compiler is not None else {}
    asset_dir = base.pop("assetdir", "")
    mesh_dir = base.pop("meshdir", asset_dir)
    texture_dir = base.pop("texturedir", asset_dir)
    for node in root.iter():
        if physics:
            # Replay's _patch_xml removes material assets and geom references.
            # Full MuJoCo XML may reference those assets from sites and tendons too.
            node.attrib.pop("material", None)
        file = node.get("file")
        if not file:
            continue
        file = file.replace("\\", "/")
        folder = texture_dir if node.tag == "texture" else mesh_dir
        full = file if file.startswith("/") or re.match(r"^[A-Za-z]:/", file) else f"{folder}/{file}" if folder else file
        full = full.replace("\\", "/")
        for marker, directory in roots.items():
            if directory is not None and marker in full:
                candidate = directory / full.split(marker, 1)[1]
                if candidate.is_file():
                    full = str(candidate.resolve())
                    break
        else:
            if not Path(full).is_file() and not Path(file).is_absolute() and not re.match(r"^[A-Za-z]:/", file):
                matches = {p.resolve() for d in roots.values() if d is not None
                           for p in (d / full, d / file) if p.is_file()}
                if len(matches) == 1:
                    full = str(matches.pop())
        node.set("file", full)
    return ET.tostring(root, encoding="unicode")


def _render_episode(simulator, episode, roots):
    states, _, _, xml = _payload(episode)
    env = simulator.env.env
    env.reset_from_xml_string(_model_xml(xml, roots, physics=False))
    sim = simulator.env.sim
    if states[0].shape != sim.get_state().flatten().shape:
        raise ValueError(f"{episode.path}: saved states do not match EGL model")
    rgb = np.empty((episode.n, *RGB_SHAPE), dtype=np.uint8)
    for i, state in enumerate(states[1:episode.n + 1]):
        sim.set_state_from_flattened(state)
        sim.forward()
        obs = env._get_observations(force_update=True)
        for view, keys in enumerate(VIEWS):
            image = Image.fromarray(_upright(obs, *keys))
            rgb[i, view] = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
    episode.cache.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=episode.cache.parent) as td:
        temp_cache = Path(td) / episode.cache.name
        np.save(temp_cache, rgb, allow_pickle=False)
        temp_cache.replace(episode.cache)


def _render(args, pending):
    source = args.libero_src.resolve(strict=True)
    root = source / "libero" / "libero"
    uid = _read_json(args.mvp_dataset / "manifest.json")["tasks"][0]["task_uid"] if args.mvp_dataset else None
    bddl = _bddl_path(root, args.bddl_file, uid)
    sys.path.insert(0, str(source))
    with tempfile.TemporaryDirectory(prefix="exwm-libero-") as config:
        os.environ["LIBERO_CONFIG_PATH"] = config
        paths = {"benchmark_root": root, "bddl_files": root / "bddl_files", "assets": root / "assets",
                 "init_states": root / "init_files", "datasets": root.parent / "datasets"}
        (Path(config) / "config.yaml").write_text(json.dumps({k: str(v) for k, v in paths.items()}), encoding="utf-8")
        roots = _asset_roots(args)
        sim = Simulator(root, bddl)
        try:
            for episode in pending:
                _render_episode(sim, episode, roots)
        finally:
            sim.close()


def _replay_corrective(episode, states, actions, xml, rgb, fn_thresh):
    # Adapt one episode in memory to replay's HDF5 input. Cached RGB is already
    # 96x96, so replay's resize is an identity and its flip restores the cache.
    with io.BytesIO() as buffer:
        with h5py.File(buffer, "w") as h5:
            group = h5.create_group(f"data/{episode.path.stem}")
            group["states"] = states
            group["actions"] = actions
            obs = group.create_group("obs")
            obs["joint_states"] = states[1:, 1:8]
            obs["gripper_states"] = states[1:, 8:10]
            for view, key in enumerate(("agentview_rgb", "eye_in_hand_rgb")):
                obs[key] = rgb[:, view, :, ::-1, :].transpose(0, 2, 3, 1)
        spec = {"path": buffer, "demo_name": episode.path.stem, "model_file": xml}
        result = _replay_episode(spec, None, fn_thresh)
    if result["object_map"] != OBJECT_SLOTS:
        raise ValueError(f"{episode.path}: object slots differ from MVP: {result['object_map']}")
    return result


def _load_columns(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _make_windows(start, n, parent, uid):
    steps = np.arange(18, n - 2, dtype=np.int64)
    roots = start + steps
    horizons = np.where(steps + 8 <= n - 1, 8, 2)
    ahead = np.arange(1, 9)
    return steps, {"root_frame_idx": roots, "prev_frame_idx": roots - 2,
                   "post_frame_idx": np.where(ahead <= horizons[:, None], roots[:, None] + ahead, -1),
                   "parent_id": np.full(len(steps), parent), "episode_uid": np.full(len(steps), uid),
                   "task_idx": np.zeros(len(steps), np.int32), "horizon_pool": horizons.astype(np.uint8),
                   "split": np.zeros(len(steps), np.uint8)}


def _expert_target_mask(raw_phases, steps, horizons, n):
    if raw_phases.shape != (n + 1,) or raw_phases.dtype.kind not in "US":
        raise ValueError("Expected one string phase per raw action, including the terminal row")
    phases = raw_phases.astype(str)
    if np.any(np.char.str_len(phases) == 0):
        raise ValueError("Empty raw phase label")
    disturbed = np.array([phase == "OPEN_IDLE" or any(marker in phase for marker in
                          ("DISTURB", "PERTURB", "POLICY_FAIL")) for phase in phases])
    counts = np.r_[0, np.cumsum(disturbed)]
    # Replay stores raw action f+1 at frame f. Exclude the entire target chunk
    # if any command was disturbed; preserve the frame table and its history.
    return counts[steps + horizons + 1] == counts[steps + 1]


def _append_columns(base, extra):
    merged = {}
    for key, blocks in extra.items():
        original = base[key]
        if any(block.shape[1:] != original.shape[1:] or
               (block.dtype != original.dtype and not (block.dtype.kind == original.dtype.kind == "U"
                                                        and block.dtype.itemsize <= original.dtype.itemsize))
               for block in blocks):
            raise ValueError(f"Corrective column {key!r} differs from the MVP schema")
        merged[key] = np.concatenate([original, *blocks]) if blocks else original
    return merged


def _verify_mvp(guard):
    manifest = guard.manifest
    if manifest.get("schema_version") != SCHEMA_VERSION or len(manifest["tasks"]) != 1:
        raise ValueError("Expected the Task 0 LIBERO Spatial MVP dataset")
    episodes = manifest["episodes"]
    val_ids, train_ids = manifest["val_episode_ids"], manifest["train_episode_ids"]
    if (len(episodes) != 50 or len(set(train_ids)) != len(train_ids) or len(train_ids) != 40 or
            len(set(val_ids)) != len(val_ids) or len(val_ids) != 10 or set(train_ids) & set(val_ids) or
            set(train_ids) != {row["episode_uid"] for row in episodes if row["split"] == 0} or
            set(val_ids) != {row["episode_uid"] for row in episodes if row["split"] == 1} or
            guard.val_parent_ids != {row["parent_id"] for row in episodes if row["split"] == 1} or
            guard.train_parent_ids != {row["parent_id"] for row in episodes if row["split"] == 0} or
            len(guard.val_states) != len(guard.val_parent_ids) or
            guard.val_parent_ids & guard.train_parent_ids or
            manifest["split_assertions"]["parent_intersection_empty"] is not True):
        raise ValueError("MVP must contain 40 train and the 10 original validation episodes, with all val resets available")
    if any(manifest["object_selection"][row["episode_uid"]]["selected"] != OBJECT_SLOTS for row in episodes):
        raise ValueError("MVP object slots differ from Task 0 replay")
    task_source = manifest["tasks"][0]["source"]
    source_meta = next((source for source in manifest["sources"] if source["path"] == task_source), None)
    if source_meta is None or sha256_file(guard.source) != source_meta["sha256"]:
        raise ValueError(f"Leak guard HDF5 differs from the original MVP source: {guard.source}")
    for name in DATA_FILES:
        path = guard.dataset_dir / name
        if sha256_file(path) != manifest["files"][name]["sha256"]:
            raise ValueError(f"MVP SHA-256 mismatch: {path}")


def _calibration_residual(frames, calibration):
    slope = np.asarray(calibration["slope"], dtype=np.float64)
    offset = np.asarray(calibration["offset_m"], dtype=np.float64)
    take = frames["split"] == 0
    q = frames["prop18"][take, 16:18].astype(np.float64)
    delta = frames["finger_pos"][take].astype(np.float64) - frames["tcp_pos"][take, None].astype(np.float64)
    local = np.einsum("bfi,bij->bfj", delta, frames["tcp_rot"][take].astype(np.float64))
    residual = float(np.max(np.abs(q[..., None] * slope + offset - local)))
    if not residual < 1e-5:
        raise ValueError(f"Merged train finger calibration residual {residual:.9g} m must be < 1e-5 m")
    return residual


def _merge(args, selected, guard, output):
    manifest = guard.manifest
    frames = _load_columns(guard.dataset_dir / "frames.npz")
    windows = _load_columns(guard.dataset_dir / "windows.npz")
    frame_blocks = {key: [] for key in frames}
    window_blocks = {key: [] for key in windows}
    original_rgb = np.load(guard.dataset_dir / "rgb.npy", mmap_mode="r", allow_pickle=False)
    start = len(frames["actions"])
    if original_rgb.shape != (start, *RGB_SHAPE) or original_rgb.dtype != np.uint8:
        raise ValueError("MVP RGB shape or dtype differs from replay schema")
    num_windows = len(windows["root_frame_idx"])
    sidecar = {"window_is_corrective": [np.zeros(num_windows, np.bool_)],
               "window_is_recovery_region": [np.zeros(num_windows, np.bool_)],
               "window_family": [np.full(num_windows, "")], "window_source": [np.full(num_windows, "")]}
    rgb = np.lib.format.open_memmap(output / "rgb.npy", mode="w+", dtype=np.uint8,
                                    shape=(start + sum(ep.n for ep in selected), *RGB_SHAPE))
    try:
        for i in range(0, start, 128):
            rgb[i:min(i + 128, start)] = original_rgb[i:min(i + 128, start)]
        roots = _asset_roots(args)
        train_parents = set(manifest["train_parent_ids"])
        train_uids = set(manifest["train_episode_ids"])
        reports = []
        filtered_disturb_windows = 0
        dt_error = manifest["clock_alignment"]["max_abs_dt_error_s"]
        for episode in selected:
            states, actions, init, xml = _payload(episode)
            report = guard.check_candidate(episode.parent, init)
            digest = sha256_file(episode.path)
            task_uid = manifest["tasks"][0]["task_uid"]
            uid = f"{task_uid}::corrective::{episode.path.stem}::{digest[:24]}"
            if uid in train_uids or uid in manifest["val_episode_ids"]:
                raise ValueError(f"Duplicate episode UID {uid} from {episode.path}")
            model_xml = _model_xml(xml, roots, physics=True)
            replay = _replay_corrective(episode, states, actions, model_xml, _load_cache(episode),
                                        float(manifest["config"]["fn_thresh_n"]))
            n = episode.n
            rgb[start:start + n] = replay["rgb"]
            replay.update(episode_idx=np.full(n, len(manifest["episodes"]), np.int32),
                          step_in_ep=np.arange(n, dtype=np.int32), task_idx=np.zeros(n, np.int32),
                          split=np.zeros(n, np.uint8))
            for key, blocks in frame_blocks.items():
                blocks.append(replay[key])
            steps, win = _make_windows(start, n, episode.parent, uid)
            with np.load(episode.path, allow_pickle=False) as data:
                if "phases" not in data:
                    raise ValueError(f"{episode.path}: missing raw action phases")
                raw_phases = data["phases"]
            keep = _expert_target_mask(raw_phases, steps, win["horizon_pool"], n)
            filtered_disturb_windows += int((~keep).sum())
            steps = steps[keep]
            for key, blocks in window_blocks.items():
                blocks.append(win[key][keep])
            sidecar["window_is_corrective"].append(np.ones(len(steps), np.bool_))
            sidecar["window_is_recovery_region"].append(steps + 1 >= episode.recovery_start)
            sidecar["window_family"].append(np.full(len(steps), episode.family))
            sidecar["window_source"].append(np.full(len(steps), episode.source))
            manifest["episodes"].append({"episode_uid": uid, "parent_id": episode.parent, "task_idx": 0,
                                         "split": 0, "frames": n, "family": episode.family,
                                         "source": episode.source, "collection_seed": episode.seed,
                                         "recovery_start_step": episode.recovery_start})
            manifest["object_selection"][uid] = {"selected": replay["object_map"],
                                                 "free_body_count": replay["object_count"]}
            reports.append(report)
            dt_error = max(dt_error, replay["clock_stats"]["max_abs_dt_error_s"])
            train_uids.add(uid)
            train_parents.add(episode.parent)
            start += n
        rgb.flush()
    finally:
        del rgb

    intersection = train_parents & guard.val_parent_ids
    if intersection or len(manifest["val_episode_ids"]) != 10:
        raise AssertionError("Corrective package changed the validation split")
    manifest["train_episode_ids"] = sorted(train_uids)
    manifest["train_parent_ids"] = sorted(train_parents)
    manifest["split_assertions"].update(parent_intersection_empty=True, parent_intersection_count=0,
                                        train_parent_count=len(train_parents))
    manifest["clock_alignment"]["max_abs_dt_error_s"] = dt_error
    manifest["created_by"] = "exwm_tcc.corrective.package_dataset"
    frames = _append_columns(frames, frame_blocks)
    windows = _append_columns(windows, window_blocks)
    residual = _calibration_residual(frames, manifest["calibration"])
    manifest["corrective"] = {"episodes": len(selected), "mvp_manifest_sha256": sha256_file(guard.dataset_dir / "manifest.json"),
                              "family_counts": dict(Counter(ep.family for ep in selected)),
                              "filtered_disturb_windows": filtered_disturb_windows,
                              "merged_train_finger_max_abs_residual_m": residual,
                              "min_val_state_l2": min((r["min_val_state_l2"] for r in reports), default=None)}
    valid_count = frames["event_valid"].sum(0)
    manifest["events"].update(valid_count=valid_count.tolist(), positive_rate=(
        (frames["events"] & frames["event_valid"]).sum(0) / np.maximum(valid_count, 1)).tolist())
    np.savez(output / "frames.npz", **frames)
    np.savez(output / "windows.npz", **windows)
    np.savez(output / "corrective_meta.npz", **{key: np.concatenate(blocks) for key, blocks in sidecar.items()})
    manifest["files"] = {name: {"sha256": sha256_file(output / name), "bytes": (output / name).stat().st_size}
                         for name in (*DATA_FILES, "corrective_meta.npz")}
    atomic_write_json(output / "manifest.json", manifest)


def _package(args, selected):
    if not args.skip_torch_verify:
        from ..dataset import LiberoDataset

    output = args.out_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    guard = ValLeakGuard(args.mvp_dataset, args.hdf5)
    _verify_mvp(guard)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as td:
        staging = Path(td) / "dataset"
        staging.mkdir()
        _merge(args, selected, guard, staging)
        if not args.skip_torch_verify:
            for split in ("train", "val"):
                dataset = LiberoDataset(staging, split=split, verify_sha=True)
                del dataset.bank  # Release the RGB memmap before moving the folder on Windows.
        if output.exists():
            output.rmdir()
        staging.rename(output)
    print(f"Packaged 50 MVP episodes plus {len(selected)} corrective train episodes into {output}")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--render-only", action="store_true")
    mode.add_argument("--package", action="store_true")
    parser.add_argument("--skip-torch-verify", action="store_true",
                        help="Package in the simulator environment; verify both LiberoDataset folds separately")
    parser.add_argument("--corrective-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--mvp-dataset", type=Path)
    parser.add_argument("--hdf5", type=Path, help="Override the MVP's Task 0 HDF5 source for the leak guard")
    parser.add_argument("--out-dir", "--out", type=Path)
    parser.add_argument("--max-corrective", type=int)
    parser.add_argument("--families", type=lambda value: [x.strip() for x in value.split(",")], metavar="A,B")
    parser.add_argument("--corrective-seed", type=int, help="Keep episodes from this collection seed")
    parser.add_argument("--libero-src", type=Path, default=LIBERO_SRC)
    parser.add_argument("--bddl-file", type=Path)
    parser.add_argument("--graphics-dir", type=Path, default=GRAPHICS)
    parser.add_argument("--robosuite-assets", type=Path)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = _parser()
    args = parser.parse_args(argv)
    if args.package and (args.mvp_dataset is None or args.out_dir is None):
        parser.error("--package requires --mvp-dataset and --out-dir")
    if args.max_corrective is not None and args.max_corrective < 0:
        parser.error("--max-corrective must be nonnegative")
    if args.skip_torch_verify and not args.package:
        parser.error("--skip-torch-verify requires --package")
    if args.families and set(args.families) - set(ALL_FAMILIES):
        parser.error(f"--families must be selected from {', '.join(ALL_FAMILIES)}")
    selected = _selected_episodes(args)
    if args.package:
        _package(args, selected)
    else:
        egl = _egl_env(args.graphics_dir)
        pending = []
        for episode in selected:
            try:
                _load_cache(episode)
            except (ValueError, OSError, EOFError):
                pending.append(episode)
        if pending and any(egl[key] != os.environ.get(key) for key in
                           ("MUJOCO_GL", "__EGL_VENDOR_LIBRARY_FILENAMES", "LD_LIBRARY_PATH")):
            # The dynamic linker reads LD_LIBRARY_PATH when Python starts.
            return subprocess.run([sys.executable, "-m", "exwm_tcc.corrective.package_dataset", *argv], env=egl).returncode
        if pending:
            _render(args, pending)
        print(f"Rendered {len(pending)} episodes at {CAMERA_SIZE}x{CAMERA_SIZE}, reused {len(selected) - len(pending)} caches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
