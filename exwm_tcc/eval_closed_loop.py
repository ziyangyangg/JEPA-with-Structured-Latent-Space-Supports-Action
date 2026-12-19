"""Evaluate EX-WM online on paired LIBERO Spatial task resets.

On A100, source the EX-WM env.sh and set CUDA_VISIBLE_DEVICES to the assigned
GPU(s) before launching this module with .venv/bin/python.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Thread

import numpy as np

from . import atomic_write_json, sha256_file
from .libero_sim_worker import (
    CAMERA_SIZE, CONTROL_FREQ, IMAGE_SIZE, LIBERO_SRC, NVME, is_task0,
    issued_action, unpack_array,
)


ARM_NAMES = ("M00", "M01", "M10", "M11")
GRAPHICS = Path(os.environ.get("EXWM_GRAPHICS") or
                Path(__file__).resolve().parents[2] / ".tools/contactworld-sim/graphics")
RGB_SHAPE = (2, 3, IMAGE_SIZE, IMAGE_SIZE)
VIS_SHAPE = (CAMERA_SIZE, CAMERA_SIZE, 3)
ANCHORS = (0, 10, 14, 16)
OPEN_IDLE = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
STAGES = ("stage1_reached_bowl", "stage2_lifted_bowl", "stage3_over_plate", "stage4_success")
FOLDS = {"val_10": ("val", 10), "train_5": ("train", 5)}


class SimWorker:
    def __init__(self, args):
        env = os.environ.copy()
        mask = env.get("CUDA_VISIBLE_DEVICES", "")
        if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", mask):
            raise ValueError("Set CUDA_VISIBLE_DEVICES to the assigned GPU index or comma-separated indices")
        if env.get("MUJOCO_EGL_DEVICE_ID") not in (None, *mask.split(",")):
            raise ValueError("MUJOCO_EGL_DEVICE_ID must be in CUDA_VISIBLE_DEVICES")
        env["MUJOCO_GL"] = "egl"
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(GRAPHICS / "nvidia_egl_icd.json")
        library = str(GRAPHICS / "libroot/usr/lib/x86_64-linux-gnu")
        inherited = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = f"{library}:{inherited}" if inherited else library
        cmd = [str(args.sim_python), "-u", str(Path(__file__).with_name("libero_sim_worker.py")),
               "--libero-src", str(args.libero_src)]
        if getattr(args, "task_uid", None):
            cmd += ["--task-uid", str(args.task_uid)]
        if args.bddl_file is not None:
            cmd += ["--bddl-file", str(args.bddl_file)]
        self.timeout = args.sim_timeout
        self.lines = Queue()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     encoding="utf-8", bufsize=1, env=env)
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()
        self.usable = True

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.lines.put(line)
        finally:
            self.lines.put(None)

    def call(self, cmd, **fields):
        if not self.usable:
            raise RuntimeError("LIBERO worker connection is closed")
        payload = json.dumps({"cmd": cmd, **fields}, separators=(",", ":"), allow_nan=False)
        try:
            self.proc.stdin.write(payload + "\n")
            self.proc.stdin.flush()
            line = self.lines.get(timeout=self.timeout)
            if line is None:
                raise RuntimeError(f"LIBERO worker exited during {cmd} (see stderr)")
            reply = json.loads(line)
        except Empty as exc:
            self.usable = False
            raise TimeoutError(f"LIBERO worker timed out during {cmd}") from exc
        except (OSError, ValueError, RuntimeError):
            self.usable = False
            raise
        if reply.pop("ok", False) is not True:
            raise RuntimeError(f"LIBERO worker {cmd}: {reply.get('error', 'missing status')}")
        return reply

    def __enter__(self):
        try:
            self.info = self.call("describe")
            if self.info["control_freq"] != CONTROL_FREQ:
                raise ValueError("Unexpected LIBERO control frequency")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_):
        try:
            if self.usable and self.proc.poll() is None:
                self.call("close")
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"LIBERO worker cleanup: {exc}", file=sys.stderr)
        finally:
            self.usable = False
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.reader.join(timeout=5)
            self.proc.stdout.close()


@dataclass(frozen=True)
class Episode:
    uid: str
    parent: str
    demo: str
    fold: str
    replay_frame: int


def _select_episodes(manifest, oracle, task_idx=0, val_count=10, train_count=5):
    if not 0 <= task_idx < len(manifest["tasks"]):
        raise ValueError(f"task_idx {task_idx} is outside manifest task table")
    task = manifest["tasks"][task_idx]
    episode_index = {}
    frame = 0
    for row in manifest["episodes"]:
        episode_index[row["episode_uid"]] = row, frame
        frame += row["frames"]

    episodes = []
    folds = {"val_" + str(val_count): ("val", val_count)}
    if train_count:
        folds["train_" + str(train_count)] = ("train", train_count)
    for fold, (split, count) in folds.items():
        if oracle and split == "train":
            continue
        candidates = []
        for uid in manifest[f"{split}_episode_ids"]:
            row, first = episode_index[uid]
            if row["task_idx"] != task_idx:
                continue
            task_uid, source_name, demo = uid.rsplit("::", 2)
            if (task_uid != task["task_uid"] or source_name != Path(task["source"]).name
                    or not re.fullmatch(r"demo_\d+", demo) or row["split"] != int(split == "val")):
                raise ValueError(f"Invalid task {task_idx} episode in the {split} fold: {uid}")
            candidates.append(Episode(uid, row["parent_id"], demo, fold, first))
        if len(candidates) < count:
            raise ValueError(f"Expected at least {count} task {task_idx} {split} episodes, found {len(candidates)}")
        episodes.extend(candidates[:count])
    if len({ep.parent for ep in episodes}) != len(episodes) or len({ep.demo for ep in episodes}) != len(episodes):
        raise ValueError("Paired initial states must be distinct across both folds")
    return episodes, Path(task["source"])


def _identity(ep):
    return {"episode_uid": ep.uid, "parent_id": ep.parent, "demo": ep.demo, "split": ep.fold}


def _reference_images(obs):
    wrist_key = "eye_in_hand_rgb" if "eye_in_hand_rgb" in obs else "robot0_eye_in_hand_rgb"
    return tuple(np.asarray(obs[key][0], dtype=np.uint8)[::-1] for key in ("agentview_rgb", wrist_key))


def _alignment(reply, images, prop):
    def pixel_mae(key, target):
        frame = unpack_array(reply[key], VIS_SHAPE, np.uint8)
        if target.shape != frame.shape:
            raise ValueError(f"Unexpected HDF5 {key} shape: {target.shape}")
        return float(np.abs(frame.astype(np.int16) - target).mean())

    live_prop = unpack_array(reply["prop18"], (18,), np.float32)
    return {"rgb_mae_agentview": pixel_mae("agentview", images[0]),
            "rgb_mae_wrist": pixel_mae("wrist", images[1]),
            "prop18_max_err": float(np.abs(live_prop - prop).max())}


def _oracle(args, sim, demos, episodes, manifest):
    # The replay adapter computes prop18 with mj_forward(states[1]) in the
    # recorded XML. Its first row is the matching reference for HDF5 obs[0].
    offset = manifest["clock_alignment"]["state_obs_offset"]
    if offset != 1:
        raise ValueError(f"Expected HDF5 obs[0] aligned with states[1], got states[{offset}]")
    with np.load(args.dataset / "frames.npz", allow_pickle=False) as frames:
        prop = frames["prop18"]
        step_in_ep = frames["step_in_ep"]
    rows = []
    for ep in episodes:
        g = demos[ep.demo]
        actions = np.asarray(g["actions"][:], dtype=np.float32)
        if (actions.ndim != 2 or actions.shape[1] != 7 or len(actions) < 2
                or not np.isfinite(actions).all() or (np.abs(actions[:, :6]) > 1).any()
                or not np.isin(actions[:, 6], (-1.0, 1.0)).all()):
            raise ValueError(f"{ep.demo}: oracle requires native actions that need no clipping")
        if len(g["states"]) != len(actions):
            raise ValueError(f"{ep.demo}: expected equal numbers of recorded states and actions")
        ref = prop[ep.replay_frame]
        if step_in_ep[ep.replay_frame] != 0:
            raise ValueError(f"{ep.demo}: replay frame does not start an episode")
        raw_obs = g["obs"]
        if (not np.array_equal(ref[:7], raw_obs["joint_states"][0].astype(np.float32))
                or not np.array_equal(ref[16:18], raw_obs["gripper_states"][0].astype(np.float32))):
            raise ValueError(f"{ep.demo}: replay prop18 disagrees with HDF5 obs[0]")
        images = _reference_images(raw_obs)
        obs = sim.call("reset", init_state=g["states"][0].tolist(), seed=args.seed, return_vis=True)
        row = {**_identity(ep), "steps": len(actions), "state_obs_offset": offset,
               **{f"init_{k}": v for k, v in _alignment(obs, images, ref).items()}}
        success = False
        for i, action in enumerate(actions):
            obs = sim.call("step", action=action.tolist(), return_vis=i == 0)
            success |= obs["metrics"]["success"]
            if i == 0:
                row.update({f"after_first_step_{k}": v for k, v in _alignment(obs, images, ref).items()})
        row.update(success=success, final_success=obs["metrics"]["success"])
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    count = sum(row["success"] for row in rows)
    return {"kind": "oracle", "episodes": rows, "successes": count, "total": len(rows),
            "success_rate": count / len(rows), "passed": count == len(rows)}


def _window(rgb_hist, prop_hist, act_hist, t, device):
    import torch
    from exwm_core.bridge.routes import move
    from exwm_core.model import encoder as E

    indices = [max(0, t + offset) for offset in range(-16, 1)]
    rgb = torch.from_numpy(np.stack([rgb_hist[indices[i]] for i in ANCHORS])[None])
    q = torch.from_numpy(np.stack([prop_hist[i] for i in indices])[None])
    actions = torch.from_numpy(np.stack([act_hist[i] if i >= 0 else OPEN_IDLE
                                        for i in range(t - 16, t)])[None])
    times = torch.arange(-16, 1, dtype=torch.float32).mul_(.05)[None]
    camera_times = times[:, ANCHORS, None].expand(-1, -1, 2).contiguous()
    cameras = E.CameraHistory("world", rgb, camera_times,
                              torch.ones_like(camera_times, dtype=torch.bool),
                              torch.zeros_like(camera_times, dtype=torch.bool),
                              q.new_zeros(2, 3, 3), q.new_zeros(2, 4, 4))
    robot = E.RobotHistory("D293_OSC", "world", q, torch.ones_like(q, dtype=torch.bool),
                           times, actions, torch.ones_like(actions, dtype=torch.bool))
    return move(E.ObservationWindow(cameras, robot), device)


def _root_history(roots, ep, t):
    if t >= 2:
        return (roots.pop(t - 2),)
    first = roots[0]
    snapshot = replace(first.snapshot, keys=(replace(first.snapshot.keys[0], root=f"{ep.uid}@{14 + t}"),))
    return (replace(first, snapshot=snapshot),)


@dataclass
class Milestones:
    initial_bowl_z: float
    min_tcp_to_bowl_m: float = float("inf")
    max_bowl_lift_m: float = 0.0
    min_bowl_to_plate_xy_m: float = float("inf")
    bilateral_bowl_contact: bool = False
    over_plate: bool = False
    success: bool = False

    def update(self, metrics):
        lift = metrics["bowl_pos"][2] - self.initial_bowl_z
        xy = metrics["bowl_to_plate_xy_m"]
        self.min_tcp_to_bowl_m = min(self.min_tcp_to_bowl_m, metrics["tcp_to_bowl_m"])
        self.max_bowl_lift_m = max(self.max_bowl_lift_m, lift)
        self.min_bowl_to_plate_xy_m = min(self.min_bowl_to_plate_xy_m, xy)
        self.bilateral_bowl_contact |= metrics["bilateral_bowl_contact"]
        self.success |= metrics["success"]
        self.over_plate |= self.success or (xy < .08 and lift > .01)

    def stages(self):
        return dict(zip(STAGES, (self.min_tcp_to_bowl_m < .06, self.max_bowl_lift_m > .03,
                                 self.over_plate, self.success), strict=True))

    def stage_number(self):
        return max((i for i, active in enumerate(self.stages().values(), 1) if active), default=0)


def _rollout(args, sim, ep, init_state, mode, net, world, ds, words_0, device, video_path, gt_actions=None):
    from exwm_core.bridge.routes import observed
    from exwm_core.model.decoder import SampleKey

    warm = int(args.warm_start_steps)
    if warm > 0 and (gt_actions is None or len(gt_actions) < warm):
        raise ValueError(f"{ep.demo} has fewer than {warm} GT actions for warm start")
    obs = sim.call("reset", init_state=init_state.tolist(), seed=args.seed)
    initial = obs["metrics"]
    warm_end_metrics = None
    milestones = Milestones(initial["bowl_pos"][2])
    if warm == 0:
        milestones.update(initial)
    if video_path is not None:
        sim.call("video_start", path=str(video_path), mode=mode, demo=ep.demo)
        sim.call("video_frame", step=0, stage=milestones.stage_number())

    rgb_hist, prop_hist, act_hist, roots = [], [], [], {}
    chunk = None
    ensemble = {}
    k = args.replan_every
    steps = 0
    reward = 0.0
    done = False
    for t in range(args.max_steps):
        if milestones.success or done:
            break
        rgb_hist.append(unpack_array(obs["rgb"], RGB_SHAPE, np.uint8))
        prop_hist.append(unpack_array(obs["prop18"], (18,), np.float32))
        in_warm = t < warm
        plan_now = (not in_warm) and ((t - warm) % k == 0)
        needed_as_history = (t + 2 >= warm) and (t + 2 < args.max_steps) and ((t + 2 - warm) % k == 0)
        if plan_now or needed_as_history:
            key = SampleKey(ep.parent, 0, f"{ep.uid}@{16 + t}", "observed", 0,
                            "D293_OSC", "world", (0, 1), "LIBERO_Spatial_v1")
            window = _window(rgb_hist, prop_hist, act_hist, t, device)
            _, root, _ = observed(world, window, (key,), decode=False)
            root = ds.bank.calibrate(root)
            if needed_as_history or (warm == 0 and t == 0):
                roots[t] = root
        if in_warm:
            action = issued_action(gt_actions[t])
        else:
            if plan_now:
                from .entity_fix import patch_joint_entity_attn
                with patch_joint_entity_attn(net, **getattr(net, "_joint_entity_fix", {"mode": "none"})):
                    chunk = net.action_only(root, words_0, _root_history(roots, ep, t))
                if tuple(chunk.shape) != (1, 8, 7):
                    raise ValueError(f"Expected action chunk [1, 8, 7], got {tuple(chunk.shape)}")
                chunk = chunk[0].float().cpu().numpy()
                if args.ensemble_alpha > 0 and k < 8:
                    start = t - warm
                    for offset, prediction in enumerate(chunk):
                        ensemble.setdefault(start + offset, []).append((start, prediction.copy()))
            if args.ensemble_alpha > 0 and k < 8:
                now = t - warm
                predictions = ensemble.get(now, ())
                if not predictions:
                    raise RuntimeError(f"No action ensemble covers policy step {now}")
                weights = np.asarray([np.exp(-args.ensemble_alpha * (now - start)) for start, _ in predictions])
                values = np.stack([prediction for _, prediction in predictions])
                arm = np.average(values[:, :6], axis=0, weights=weights)
                jaw_vote = float(np.average(np.where(values[:, 6] >= 0, 1., -1.), weights=weights))
                action = issued_action(np.r_[arm, 1. if jaw_vote >= 0 else -1.])
            else:
                action = issued_action(chunk[(t - warm) % k])
        obs = sim.call("step", action=action.tolist())
        act_hist.append(action)
        steps = t + 1
        reward += obs["reward"]
        done = obs["done"]
        if in_warm:
            if t == warm - 1:
                warm_end_metrics = obs["metrics"]
                milestones.update(warm_end_metrics)
        else:
            milestones.update(obs["metrics"])
        if video_path is not None:
            sim.call("video_frame", step=steps, stage=milestones.stage_number())

    if video_path is not None:
        sim.call("video_end")
    return {**_identity(ep), **milestones.stages(),
            "steps": steps, "warm_start_steps": warm, "done": done,
            "success": milestones.success, "return": reward,
            "termination": "success" if milestones.success else "done" if done else "max_steps",
            "initial_metrics": initial, "warm_start_end_metrics": warm_end_metrics,
            "final_metrics": obs["metrics"],
            "min_tcp_to_bowl_m": milestones.min_tcp_to_bowl_m,
            "max_bowl_lift_m": milestones.max_bowl_lift_m,
            "min_bowl_to_plate_xy_m": milestones.min_bowl_to_plate_xy_m,
            "bilateral_bowl_contact": milestones.bilateral_bowl_contact,
            "video": str(video_path) if video_path is not None else None}


def _summaries(rows):
    summary = {}
    for fold, (_, expected) in FOLDS.items():
        cohort = [row for row in rows if row["split"] == fold]
        if len(cohort) != expected:
            raise ValueError(f"{fold} must contain {expected} episodes, got {len(cohort)}")
        summary[fold] = {"total": expected,
                         "mean_steps": sum(row["steps"] for row in cohort) / expected}
        for stage in STAGES:
            if any(type(row[stage]) is not bool for row in cohort):
                raise ValueError(f"{stage} must be a boolean in every episode")
            count = sum(row[stage] for row in cohort)
            summary[fold][stage] = {"count": count, "rate": count / expected}
    return summary


def _verify_world(world, device):
    for module in (world.formation, world.compiler, world.predictor, world.encoder.visual):
        if any(child.training for child in module.modules()):
            raise RuntimeError(f"{type(module).__name__} is not fully in eval mode")
        if any(t.device != device or t.requires_grad for t in (*module.parameters(), *module.buffers())):
            raise RuntimeError(f"{type(module).__name__} is not frozen on {device}")


def _evaluate(args, paths, sim, demos, episodes, manifest_path):
    import torch
    from .dataset import LiberoDataset
    from .eval_fast import _check_head
    from .train_fast import (
        MODES, TaskTable, _configure_precision, _install_head, _load, _make_joint,
        _set_center, _world, _world_state,
    )

    if not set(paths).issubset(MODES):
        raise ValueError("Requested mode is unknown to train_fast")
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    _configure_precision("fp32")
    ds = LiberoDataset(args.dataset, split="train", verify_sha=False)
    dyn_sha = sha256_file(args.dynamics)
    dynamics_blob = _load(args.dynamics)
    dyn_state = _world_state(dynamics_blob)
    world = _world(ds, device, ckpt=args.dynamics, blob=dynamics_blob,
                   visual_cached=False, roots_only=False).eval().requires_grad_(False)
    dyn_fix = dynamics_blob.get("meta", {}).get("dyn_entity_fix", {})
    if dyn_fix.get("mode", "none") != "none":
        from .entity_fix import patch_dynamics_entity_attn
        runtime_patch = patch_dynamics_entity_attn(world.predictor, **dyn_fix)
        runtime_patch.__enter__()
        world._entity_fix_patch = runtime_patch
    _verify_world(world, device)
    words = TaskTable(ds, args.text_dir, device)
    words_0 = words.cls(words.values[args.task_idx:args.task_idx + 1],
                         words.valid[args.task_idx:args.task_idx + 1],
                         words.captions[args.task_idx:args.task_idx + 1])
    initial_states = {ep.uid: np.asarray(demos[ep.demo]["states"][0], dtype="<f8") for ep in episodes}
    gt_actions_map = (
        {ep.uid: np.asarray(demos[ep.demo]["actions"], dtype=np.float32) for ep in episodes}
        if args.warm_start_steps > 0 else {}
    )
    pairs = [{**_identity(ep), "init_state_sha256": hashlib.sha256(initial_states[ep.uid].tobytes()).hexdigest()}
             for ep in episodes]
    paired_config = {"pairs": pairs, "dynamics_sha256": dyn_sha, "replan_every": args.replan_every,
                     "warm_start_steps": args.warm_start_steps,
                     "task_idx": args.task_idx, "val_count": args.val_count,
                     "train_count": args.train_count, "task_uid": args.task_uid,
                     "ensemble_alpha": args.ensemble_alpha,
                     "max_steps": args.max_steps, "eval_split": args.eval_split, "seed": args.seed,
                     "dataset_sha256": sha256_file(manifest_path), "text_sha256": words.sha256,
                     "bddl_sha256": sha256_file(sim.info["bddl_file"])}

    for mode, path in paths.items():
        blob = _load(path)
        _check_head(ds, blob, words, dyn_sha, dyn_state)
        variant = blob.get("meta", {}).get("variant", "main")
        config_variant = blob.get("config", {}).get("variant")
        if config_variant is not None and config_variant != variant:
            raise ValueError(f"{mode} checkpoint variants disagree: meta={variant!r}, config={config_variant!r}")
        net = _make_joint(world, ds, device, mode, words, blob["meta"]["seed"], variant=variant)
        _install_head(net, blob)
        _set_center(net.physics, ds)
        net._joint_entity_fix = blob.get("meta", {}).get("joint_entity_fix", {})
        net._dyn_entity_fix = (blob.get("meta", {}).get("dyn_entity_fix")
                               or dyn_fix)
        net.eval().requires_grad_(False)
        out = args.out / f"{mode}.json" if len(paths) > 1 else args.out
        video_dir = (args.video_dir or (out.parent / f"{out.stem}_videos")).resolve()
        rows = []
        videos = 0
        with torch.no_grad():
            for ep in episodes:
                video_path = None
                if ep.fold.startswith("val_") and videos < args.save_videos:
                    video_path = video_dir / f"{mode}_{ep.demo}.mp4"
                    videos += 1
                row = _rollout(args, sim, ep, initial_states[ep.uid], mode, net, world, ds,
                               words_0, device, video_path, gt_actions=gt_actions_map.get(ep.uid))
                rows.append(row)
                print(f"{mode} {ep.fold} {ep.demo}: {row['steps']} steps, {row['termination']}", flush=True)
        result = {"kind": "closed_loop", "mode": mode, **paired_config, "episodes": rows,
                  "summary": _summaries(rows),
                  "head": {"path": str(path), "sha256": sha256_file(path), "step": blob["step"]}}
        atomic_write_json(out, result)
        print(f"{mode}: wrote {out}", flush=True)
        del net, blob


def _aggregate(paths, out):
    results = {}
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        mode = result.get("mode")
        if result.get("kind") != "closed_loop" or mode not in ARM_NAMES or mode in results:
            raise ValueError(f"Expected one closed-loop result per mode, got {path}")
        results[mode] = result
    if set(results) != set(ARM_NAMES):
        raise ValueError("Aggregate expects M00, M01, M10 and M11")
    paired_fields = ("pairs", "dynamics_sha256", "replan_every", "warm_start_steps", "max_steps",
                     "eval_split", "seed", "dataset_sha256", "text_sha256", "bddl_sha256")
    paired_fields += tuple(key for key in ("task_idx", "val_count", "train_count", "task_uid", "ensemble_alpha")
                           if all(key in result for result in results.values()))
    baseline = results["M00"]
    reference = {key: baseline.get(key, 0) if key == "warm_start_steps" else baseline[key] for key in paired_fields}
    pairs = reference["pairs"]
    if len({pair["episode_uid"] for pair in pairs}) != len(pairs):
        raise ValueError("Repeated episode in paired list")
    summaries = {}
    for mode in ARM_NAMES:
        result = results[mode]
        for key in paired_fields:
            val = result.get(key, 0) if key == "warm_start_steps" else result[key]
            if val != reference[key]:
                raise ValueError(f"{mode} differs from M00 in {key}")
        rows = result["episodes"]
        identity = ("episode_uid", "parent_id", "demo", "split")
        if ([tuple(row[k] for k in identity) for row in rows]
                != [tuple(pair[k] for k in identity) for pair in pairs]):
            raise ValueError(f"{mode} episode details do not match its ordered paired list")
        summaries[mode] = _summaries(rows)

    paired = {}
    for mode in ARM_NAMES[1:]:
        paired[mode] = {}
        for fold in FOLDS:
            outcomes = [(base, other) for base, other in zip(baseline["episodes"],
                                                            results[mode]["episodes"], strict=True)
                        if base["split"] == fold]
            paired[mode][fold] = {
                stage: {"gained": sum(not base[stage] and other[stage] for base, other in outcomes),
                        "lost": sum(base[stage] and not other[stage] for base, other in outcomes)}
                for stage in STAGES
            }
    atomic_write_json(out, {"kind": "paired_closed_loop", **reference, "summary": summaries,
                            "paired_vs_M00": paired})
    print("| Mode | Split | Reached bowl | Lifted bowl | Over plate | Success | Mean steps |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for mode in ARM_NAMES:
        for fold, row in summaries[mode].items():
            stages = " | ".join(f"{row[stage]['count']}/{row['total']} ({row[stage]['rate']:.0%})"
                                for stage in STAGES)
            print(f"| {mode} | {fold} | {stages} | {row['mean_steps']:.1f} |")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--oracle-check", action="store_true", help="replay recorded commands on selected validation resets")
    action.add_argument("--mode", choices=ARM_NAMES, help="evaluate one --head")
    action.add_argument("--heads", nargs=4, metavar="MODE=PATH", help="evaluate all four heads into --out/MODE.json")
    action.add_argument("--aggregate", nargs=4, type=Path, metavar="RESULT.json")
    parser.add_argument("--out", type=Path, required=True, help="JSON output path, or directory for --heads")
    parser.add_argument("--dataset", "--dataset-dir", dest="dataset", type=Path)
    parser.add_argument("--hdf5", type=Path, help="override the selected task HDF5 path in the dataset manifest")
    parser.add_argument("--dynamics", "--dynamics-ckpt", dest="dynamics", type=Path)
    parser.add_argument("--head", "--head-ckpt", dest="head", type=Path)
    parser.add_argument("--text-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-split", choices=("val10_train5",), default="val10_train5")
    parser.add_argument("--task-idx", type=int, default=0)
    parser.add_argument("--val-count", type=int, default=10)
    parser.add_argument("--train-count", type=int, default=5)
    parser.add_argument("--ensemble-alpha", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--replan-every", type=int, default=4)
    parser.add_argument("--warm-start-steps", type=int, default=0,
                        help="replay this many GT demo actions before handing control to the policy")
    parser.add_argument("--save-videos", type=int, default=2)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--sim-python", type=Path, default=NVME / ".venv-libero/bin/python")
    parser.add_argument("--libero-src", type=Path, default=LIBERO_SRC)
    parser.add_argument("--bddl-file", type=Path)
    parser.add_argument("--sim-timeout", type=float, default=120, help="seconds allowed per worker request")
    parser.add_argument("--seed", type=int, default=0, help="repeatable LIBERO reset seed")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.task_idx < 0 or args.val_count <= 0 or args.train_count < 0:
        parser.error("invalid task index or fold count")
    FOLDS.clear()
    FOLDS["val_" + str(args.val_count)] = ("val", args.val_count)
    if args.train_count:
        FOLDS["train_" + str(args.train_count)] = ("train", args.train_count)
    if args.aggregate:
        _aggregate(args.aggregate, args.out)
        return 0

    if args.dataset is None:
        parser.error("--dataset is required for live simulation")
    if not np.isfinite(args.sim_timeout) or args.sim_timeout <= 0 or not 0 <= args.seed < 2**32:
        parser.error("--sim-timeout must be finite and positive and --seed must fit uint32")
    if args.task_idx < 0 or args.val_count <= 0 or args.train_count < 0 or not np.isfinite(args.ensemble_alpha) or args.ensemble_alpha < 0:
        parser.error("invalid task index, fold count or ensemble alpha")
    paths = {}
    if not args.oracle_check:
        if args.dynamics is None or args.text_dir is None:
            parser.error("policy evaluation requires --dynamics and --text-dir")
        if args.max_steps <= 0 or not 1 <= args.replan_every <= 8 or args.save_videos < 0 or not 0 <= args.warm_start_steps < args.max_steps:
            parser.error("expected max-steps > 0, 1 <= replan-every <= 8, save-videos >= 0 and 0 <= warm-start-steps < max-steps")
        if args.mode:
            if args.head is None:
                parser.error("--mode requires --head")
            paths[args.mode] = args.head
        else:
            for entry in args.heads:
                mode, _, path = entry.partition("=")
                if mode not in ARM_NAMES or mode in paths or not path:
                    parser.error("--heads requires one MODE=PATH for each of M00/M01/M10/M11")
                paths[mode] = Path(path)

    import h5py

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes, source = _select_episodes(manifest, args.oracle_check, args.task_idx,
                                        args.val_count, args.train_count)
    task = manifest["tasks"][args.task_idx]
    args.task_uid = str(task["task_uid"])
    if args.bddl_file is None:
        root = args.libero_src / "libero" / "libero"
        folder = root / "bddl_files" / "libero_spatial"
        uid = str(task["task_uid"])
        stem = Path(task["source"]).stem
        instruction_stem = re.sub(r"[^a-z0-9]+", "_", str(task.get("instruction", "")).lower()).strip("_")
        matches = [x for x in folder.glob("*.bddl")
                   if uid.lower() in x.stem.lower() or x.stem.lower() == stem.lower()
                   or x.stem.lower() in stem.lower() or stem.lower() in x.stem.lower()
                   or x.stem.lower() == instruction_stem]
        if len(matches) == 1:
            args.bddl_file = matches[0]
        elif args.task_idx == 0:
            args.bddl_file = None
        else:
            parser.error(f"cannot uniquely match task_uid={uid!r} to a Spatial BDDL in {folder}")
    with h5py.File(args.hdf5 or source, "r") as h5, SimWorker(args) as sim:
        if args.oracle_check:
            result = _oracle(args, sim, h5["data"], episodes, manifest)
            result.update(bddl_file=sim.info["bddl_file"], source=h5.filename)
            atomic_write_json(args.out, result)
            print(f"Oracle: {result['successes']}/{result['total']} ({result['success_rate']:.0%})", flush=True)
            return 0 if result["passed"] else 1
        _evaluate(args, paths, sim, h5["data"], episodes, manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
