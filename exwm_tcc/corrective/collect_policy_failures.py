"""Collect Task 0 policy failures with live expert recovery and an EGL worker."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import tempfile
from threading import Thread
import traceback
from types import SimpleNamespace

import h5py
import numpy as np

from .. import atomic_write_json, sha256_file
from ..eval_closed_loop import OPEN_IDLE, RGB_SHAPE, SimWorker, _root_history, _window
from ..libero_sim_worker import CONTROL_FREQ, LIBERO_SRC, NVME, Simulator, issued_action, unpack_array
from .collect_cpu import _apply_state, _bddl, _flat_state
from .expert_controller import ExpertParams, Task0RecoveryExpert
from .leak_guard import ValLeakGuard, verify_collection_no_leak
from .package_dataset import ALL_FAMILIES, GRAPHICS, _egl_env

FAMILY = ALL_FAMILIES[-1]
PREFIX = "POLICY_FAIL_PREFIX"
REPLAN = 4
MIN_POLICY_STEPS = 20
MODES = ("M00", "M01", "M10", "M11")


def _train_resets(guard):
    m = guard.manifest
    parents = {str(ep["parent_id"]) for ep in m["episodes"] if ep["task_idx"] == 0 and ep["split"] == 0}
    val = {str(ep["parent_id"]) for ep in m["episodes"] if ep["task_idx"] == 0 and ep["split"] == 1}
    if (len(m["tasks"]) != 1 or len(parents) != 40 or len(val) != 10 or parents & val
            or parents != guard.train_parent_ids or val != guard.val_parent_ids
            or set(guard.val_parent_by_state) != val):
        raise ValueError("Expected Task 0 train_40 and all ten original val_10 resets")
    source = m["tasks"][0]["source"]
    expected_sha = next((item["sha256"] for item in m["sources"] if item["path"] == source), None)
    if not expected_sha or sha256_file(guard.source) != expected_sha:
        raise ValueError("The reset HDF5 does not match the original MVP source")
    with h5py.File(guard.source, "r") as h5:
        return {p: np.asarray(h5["data"][p.rsplit("::", 1)[-1]]["states"][0], dtype=np.float64)
                for p in sorted(parents)}


class _RecoverySession:
    """Own the live simulation, expert and raw episode tape in the LIBERO process."""

    def __init__(self, sim, guard, train):
        self.sim, self.guard, self.train = sim, guard, train
        self.env = sim.env
        self.reference_states = [state[1:] for state in train.values()]
        self.active = False

    def reset(self, parent, source, seed):
        self.active = False
        if source == "train_parent" and parent in self.train:
            initial_state = self.train[parent]
        elif source == "new_random" and parent.startswith("new_random::") and parent not in self.train:
            initial_state = None
        else:
            raise ValueError("Invalid source or parent for policy collection")
        if parent in self.guard.val_parent_ids:
            raise ValueError("Validation parents cannot be reset for policy collection")
        self.env.seed(seed)
        obs = self.env.reset()
        if initial_state is not None:
            _apply_state(self.env, initial_state)
            obs = self.env.env._get_observations(force_update=True)
        init = _flat_state(self.env)
        try:
            self.guard.check_candidate(parent, init)
        except ValueError as exc:
            return {"rejected": str(exc)}
        if initial_state is None:
            if np.any(np.linalg.norm(np.asarray(self.reference_states) - init[None, 1:], axis=1) < 1e-4):
                return {"rejected": "random_reset_not_unseen"}
            self.reference_states.append(init[1:].copy())

        self.sim._bind_model()
        self.expert = Task0RecoveryExpert(self.env, rng=np.random.default_rng(seed))
        self.parent, self.source = parent, source
        self.states, self.actions, self.phases, self.rgb = [init], [], [], []
        self.tcp = [self.expert._tcp_pos()]
        self.initial_bowl = self.expert._bowl_pos()
        self.closed_steps = 0
        self.lifted = False
        self.failure = None
        self.active = True
        return self.sim._observation(obs, False)

    def _record(self, action, phase):
        action = issued_action(action)
        obs = self.sim.step(action)
        self.actions.append(action)
        self.phases.append(phase)
        self.states.append(_flat_state(self.env))
        self.rgb.append(unpack_array(obs["rgb"], RGB_SHAPE, np.uint8))
        return obs

    def policy_step(self, action, max_policy_steps):
        if not self.active or self.failure is not None:
            raise RuntimeError("No guarded policy rollout ready to step")
        obs = self._record(action, PREFIX)
        metrics = obs["metrics"]
        expert = self.expert
        t = len(self.actions)
        self.tcp.append(np.asarray(metrics["tcp_pos"]))
        jaw = float(self.actions[-1][6])
        self.closed_steps = self.closed_steps + 1 if jaw > 0 else 0
        expert._last_jaw = jaw
        bowl = np.asarray(metrics["bowl_pos"])
        contacts = expert._finger_contacts()
        expert._update_settled_height(bowl[2], contacts)
        lift = float(bowl[2] - expert._settled_bowl_z)
        holding = jaw > 0 and len(contacts) == 2
        self.lifted |= holding and lift >= .03
        if not metrics["success"] and t >= MIN_POLICY_STEPS:
            if np.linalg.norm(self.tcp[-1] - self.tcp[-17]) < .02:
                self.failure = "tcp_stalled"
            elif self.closed_steps >= 10 and expert.finger_gap < .0068 and lift < .022 and not self.lifted:
                self.failure = "empty_close"
            elif t >= 60 and (
                (self.lifted and not holding and lift < .025)
                or (not holding and np.linalg.norm(bowl[:2] - self.initial_bowl[:2]) > .035)
                or (metrics["bowl_to_plate_xy_m"] < .08 and lift > .025)
            ):
                self.failure = "bowl_bumped_dropped_or_hovering"
            elif t >= max_policy_steps:
                self.failure = "max_policy_steps"
        obs["failure"] = self.failure
        return obs

    def recover(self, max_total_steps):
        if not self.active or self.failure is None or self.env.check_success():
            raise RuntimeError("Recovery requires a guarded, unsuccessful policy rollout")
        self.active = False
        expert = self.expert
        recovery_start = len(self.actions)
        holding = self.actions[-1][6] > 0 and len(expert._finger_contacts()) == 2
        lifted = expert._bowl_pos()[2] - expert._settled_bowl_z >= .025
        if holding and lifted:
            expert._set_phase("TRANSFER")
        expert.sync_after_perturbation(force_retract=not holding)
        if holding and not lifted:
            expert._set_phase("LIFT", restart=True)
        while len(self.actions) < max_total_steps and expert.phase not in ("DONE", "FAILED"):
            action = expert.next_action()
            self._record(action, expert.phase)
        steps = len(self.actions)
        info = {"steps": steps, "trigger": self.failure, "recovery_start_step": recovery_start,
                "retries": expert.retries, "holding_at_handover": holding}
        if not self.env.check_success():
            return {**info, "accepted": False, "reason": expert.fail_reason or "recovery_not_successful"}
        states = np.asarray(self.states)
        if (steps < 20 or not np.isfinite(states).all()
                or np.max(np.abs(np.diff(states[:, 0]) - 1 / CONTROL_FREQ)) >= 1e-5):
            return {**info, "accepted": False, "reason": "invalid_state_tape"}
        self.payload = dict(states=states, actions=np.asarray([*self.actions, OPEN_IDLE], dtype=np.float32),
                            phases=np.asarray([*self.phases, expert.phase], dtype="U24"),
                            init_state=states[0], model_xml=str(self.env.sim.model.get_xml()),
                            parent_id=self.parent, source=self.source, family=FAMILY, success=True,
                            recovery_start_step=recovery_start)
        return {**info, "accepted": True, "diagnostics": expert.diagnostics()}

    def save(self, path):
        payload, self.payload = self.payload, None
        if payload is None:
            raise RuntimeError("No successful episode to save")
        path = Path(path)
        rgb_path = path.parent.parent / "rgb_cache" / f"{path.stem}.npy"
        rgb_path.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            tmp = Path(tmp)
            np.savez_compressed(tmp / path.name, **payload)
            np.save(tmp / rgb_path.name, np.asarray(self.rgb), allow_pickle=False)
            (tmp / path.name).replace(path)
            (tmp / rgb_path.name).replace(rgb_path)
            # Packaging checks freshness against the episode's mtime.
            rgb_path.touch()


class _PolicyWorker(SimWorker):
    """Use the closed-loop evaluator's request, timeout and shutdown protocol."""

    def __init__(self, args):
        env = _egl_env(args.graphics_dir)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = [str(args.sim_python.resolve(strict=True)), "-B", "-u", "-m",
               "exwm_tcc.corrective.collect_policy_failures", "--worker",
               "--mvp-dataset", str(args.mvp_dataset.resolve()),
               "--libero-src", str(args.libero_src.resolve()), "--out-dir", str(args.out_dir.resolve())]
        if args.hdf5:
            cmd += ["--hdf5", str(args.hdf5.resolve())]
        self.timeout, self.lines = args.sim_timeout, Queue()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     encoding="utf-8", bufsize=1, env=env,
                                     cwd=Path(__file__).resolve().parents[2])
        self.usable = True
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()


def _serve(args, protocol):
    source = args.libero_src.resolve(strict=True)
    root = source / "libero" / "libero"
    sys.path.insert(0, str(source))
    os.environ["MUJOCO_GL"] = "egl"
    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".libero-config-") as config:
        os.environ["LIBERO_CONFIG_PATH"] = config
        paths = {"benchmark_root": root, "bddl_files": root / "bddl_files", "assets": root / "assets",
                 "init_states": root / "init_files", "datasets": root.parent / "datasets"}
        (Path(config) / "config.yaml").write_text(json.dumps({k: str(v) for k, v in paths.items()}),
                                                encoding="utf-8")
        guard = ValLeakGuard(args.mvp_dataset, args.hdf5)
        train = _train_resets(guard)
        bddl = _bddl(source, guard.manifest["tasks"][0])
        sim = Simulator(root, bddl)
        try:
            session = _RecoverySession(sim, guard, train)
            handlers = {name: getattr(session, name) for name in ("reset", "policy_step", "recover", "save")}
            handlers["describe"] = lambda: {"control_freq": CONTROL_FREQ, "bddl_file": str(bddl),
                                            "train_parents": list(train)}
            for line in sys.stdin:
                try:
                    request = json.loads(line)
                    cmd = request.pop("cmd")
                    result = {} if cmd == "close" else handlers[cmd](**request) or {}
                    reply = json.dumps({"ok": True, **result}, allow_nan=False, separators=(",", ":"))
                except Exception as exc:
                    traceback.print_exc(file=sys.stderr)
                    reply = json.dumps({"ok": False, "error": str(exc)})
                    cmd = None
                print(reply, file=protocol, flush=True)
                if cmd == "close":
                    break
        finally:
            sim.close()


def _rollout(sim, ep, obs, policy, max_policy_steps, max_total_steps):
    import torch
    from exwm_core.bridge.routes import observed
    from exwm_core.model.decoder import SampleKey
    from ..entity_fix import patch_dynamics_entity_attn, patch_joint_entity_attn

    net, world, ds, words, device, _ = policy
    rgbs, props, actions, roots = [], [], [], {}
    chunk = None
    with (torch.no_grad(), patch_joint_entity_attn(net, **net._joint_entity_fix),
          patch_dynamics_entity_attn(net.physics, **net._dyn_entity_fix)):
        for t in range(max_policy_steps):
            if obs["metrics"]["success"]:
                return {"accepted": False, "reason": "policy_success", "steps": t}
            rgbs.append(unpack_array(obs["rgb"], RGB_SHAPE, np.uint8))
            props.append(unpack_array(obs["prop18"], (18,), np.float32))
            plan = t % REPLAN == 0
            lag_root = t + 2 < max_policy_steps and (t + 2) % REPLAN == 0
            if plan or lag_root:
                key = SampleKey(ep.parent, 0, f"{ep.uid}@{16 + t}", "observed", 0,
                                "D293_OSC", "world", (0, 1), "LIBERO_Spatial_v1")
                _, root, _ = observed(world, _window(rgbs, props, actions, t, device), (key,), decode=False)
                root = ds.bank.calibrate(root)
                if lag_root or t == 0:
                    roots[t] = root
                if plan:
                    chunk = net.action_only(root, words, _root_history(roots, ep, t))
                    if tuple(chunk.shape) != (1, 8, 7):
                        raise ValueError(f"Expected [1, 8, 7] action chunk, got {tuple(chunk.shape)}")
                    chunk = chunk[0].float().cpu().numpy()
            action = issued_action(chunk[t % REPLAN])
            obs = sim.call("policy_step", action=action.tolist(), max_policy_steps=max_policy_steps)
            actions.append(action)
            if obs["metrics"]["success"]:
                return {"accepted": False, "reason": "policy_success", "steps": t + 1}
            if obs["failure"]:
                return sim.call("recover", max_total_steps=max_total_steps)
    raise RuntimeError("Worker did not classify an unsuccessful policy at the step limit")


def _policy(args, dynamics_sha):
    import torch
    from ..dataset import LiberoDataset
    from ..eval_closed_loop import _verify_world
    from ..eval_fast import _check_head
    from ..train_fast import TaskTable, _configure_precision, _install_head, _load, _make_joint, _set_center, _world, _world_state

    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    _configure_precision("fp32")
    ds = LiberoDataset(args.mvp_dataset, split="train", verify_sha=False)
    dyn, head = _load(args.dynamics), _load(args.head)
    text = TaskTable(ds, args.text_dir, device)
    _check_head(ds, head, text, dynamics_sha, _world_state(dyn))
    world = _world(ds, device, ckpt=args.dynamics, blob=dyn)
    _verify_world(world, device)
    net = _make_joint(world, ds, device, args.mode, text, head["meta"]["seed"],
                      head["config"].get("variant", "main"))
    _install_head(net, head)
    _set_center(net.physics, ds)
    net._joint_entity_fix = head["meta"].get("joint_entity_fix") or {"mode": "none"}
    net._dyn_entity_fix = dyn.get("meta", {}).get("dyn_entity_fix") or {}
    words = text.cls(text.values[:1], text.valid[:1], text.captions[:1])
    return net.eval().requires_grad_(False), world, ds, words, device, text.sha256


def _collect(args):
    target = args.out_dir.resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {target}")
    dynamics_sha, head_sha = sha256_file(args.dynamics), sha256_file(args.head)
    _egl_env(args.graphics_dir)
    policy = _policy(args, dynamics_sha)
    target.mkdir(parents=True, exist_ok=True)
    (target / "episodes").mkdir()
    rng = np.random.default_rng(args.seed)
    failures, triggers, counts = Counter(), Counter(), {source: Counter() for source in ("train_parent", "new_random")}
    parents, meta, starts, diagnostics = {}, {}, {}, {}
    with _PolicyWorker(args) as sim:
        train = sim.info["train_parents"]
        for idx in range(args.max_attempts):
            if len(parents) >= args.target_accepted:
                break
            source = "train_parent" if rng.random() < args.source_mix else "new_random"
            parent = str(rng.choice(train)) if source == "train_parent" else f"new_random::{args.seed}::{idx:05d}"
            counts[source]["attempted"] += 1
            obs = sim.call("reset", parent=parent, source=source, seed=args.seed + idx)
            if "rejected" in obs:
                failures["reset_rejected"] += 1
                print(f"Attempt {idx}: {obs['rejected']}", file=sys.stderr)
                continue
            name = f"ep_{idx:05d}.npz"
            ep = SimpleNamespace(parent=parent, uid=f"{parent}::policy::{idx:05d}")
            result = _rollout(sim, ep, obs, policy, args.max_policy_steps, args.max_total_steps)
            if result.get("trigger"):
                triggers[result["trigger"]] += 1
            if not result["accepted"]:
                failures[result["reason"]] += 1
                continue
            sim.call("save", path=str(target / "episodes" / name))
            counts[source]["accepted"] += 1
            parents[name] = parent
            starts[name] = result["recovery_start_step"]
            meta[name] = {"family": FAMILY, "source": source}
            diagnostics[name] = {**result["diagnostics"], "trigger": result["trigger"],
                                 "holding_at_handover": result["holding_at_handover"]}
            print(f"Accepted {len(parents)}/{args.target_accepted}: {name} ({result['trigger']})", flush=True)
    audit = verify_collection_no_leak(target, args.mvp_dataset, args.hdf5)
    if audit["episode_count"] != len(parents):
        raise RuntimeError("Collection audit disagrees with the number of saved episodes")
    manifest = {"kind": "corrective_libero_task0", "seed": args.seed, "family": FAMILY,
                "attempted": sum(row["attempted"] for row in counts.values()), "accepted": len(parents),
                "target_accepted": args.target_accepted, "target_met": len(parents) == args.target_accepted,
                "source_mix": args.source_mix, "max_attempts": args.max_attempts,
                "by_family_source": {f"{FAMILY}|{src}": dict(counts[src]) for src in counts},
                "failure_reasons": dict(failures), "handover_triggers": dict(triggers),
                "val_leak_guard": audit, "episode_parents": parents, "episode_meta": meta,
                "recovery_start_step": starts, "episode_diagnostics": diagnostics,
                "expert_params": asdict(ExpertParams()),
                "policy": {"mode": args.mode, "dynamics_sha256": dynamics_sha, "head_sha256": head_sha,
                           "warm_start_steps": 0, "replan_every": REPLAN,
                           "max_policy_steps": args.max_policy_steps, "max_total_steps": args.max_total_steps,
                           "text_sha256": policy[-1]}}
    atomic_write_json(target / "collection_manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("attempted", "accepted", "target_met", "val_leak_guard")}))
    return 0 if manifest["target_met"] else 1


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mvp-dataset", type=Path, required=True)
    p.add_argument("--hdf5", type=Path, help="Override the Task 0 HDF5 path")
    p.add_argument("--dynamics", type=Path)
    p.add_argument("--head", type=Path)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--text-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--target-accepted", type=int, default=40)
    p.add_argument("--max-attempts", type=int, default=120)
    p.add_argument("--source-mix", type=float, default=.5, metavar="TRAIN_RATIO")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--sim-python", type=Path, default=NVME / ".venv-libero/bin/python")
    p.add_argument("--libero-src", type=Path, default=LIBERO_SRC)
    p.add_argument("--graphics-dir", type=Path, default=GRAPHICS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-policy-steps", type=int, default=120)
    p.add_argument("--max-total-steps", type=int, default=280)
    p.add_argument("--sim-timeout", type=float, default=300.)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv=None):
    p = _parser()
    a = p.parse_args(argv)
    if a.worker:
        sys.stdout.flush()
        fd = sys.stdout.fileno()
        with os.fdopen(os.dup(fd), "w", encoding="utf-8", newline="\n") as protocol:
            os.dup2(sys.stderr.fileno(), fd)
            sys.stdout = sys.stderr
            _serve(a, protocol)
        return 0
    if not all((a.dynamics, a.head, a.mode, a.text_dir)):
        p.error("--dynamics, --head, --mode and --text-dir are required")
    if (not 0 < a.target_accepted <= a.max_attempts or not 0 <= a.source_mix <= 1
            or not MIN_POLICY_STEPS <= a.max_policy_steps < a.max_total_steps
            or not 0 <= a.seed <= 2**32 - a.max_attempts or not 0 < a.sim_timeout < float("inf")):
        p.error("Invalid collection limits, seed, simulator timeout or source mix")
    return _collect(a)


if __name__ == "__main__":
    raise SystemExit(main())
