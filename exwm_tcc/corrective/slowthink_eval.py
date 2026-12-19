"""Paired Task 0 evaluation with observation-only System-2 interventions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from .. import atomic_write_json, sha256_file
from .. import eval_closed_loop as baseline
from ..libero_sim_worker import issued_action, unpack_array
from .zero_priv import (
    CANDIDATE_NAMES, post_external_selector, safe_output_path, validate_payload,
)

if TYPE_CHECKING:
    from exwm_core.model.predictor import StepRoot
    from exwm_joint.model import Joint
    from exwm_joint.task import TaskWords


K = len(CANDIDATE_NAMES)
H = 8
HAND = 16
WORKSPACE_MIN = np.array([-.26, -.06, -np.inf])
WORKSPACE_MAX = np.array([.22, .35, 1.25])
BOWL_ZONE = (-.06, .19, 1.06)
PLATE_ZONE = (.07, .19, .96)
Reason = Literal["empty_grasp", "hover_place_stall", "workspace_drift", "stall_or_oscillation"]
F32 = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class ZeroPrivState:
    """Only measured robot signals, issued commands, and observation-derived model inputs."""

    prop18: F32
    act_hist: tuple[F32, ...]
    prop_hist: tuple[F32, ...]
    root: StepRoot
    past_roots: tuple[StepRoot, ...]
    net: Joint
    words_0: TaskWords
    step_t: int

    def __post_init__(self):
        if (type(self.step_t) is not int or self.step_t < 0
                or type(self.prop_hist) is not tuple or type(self.act_hist) is not tuple
                or type(self.past_roots) is not tuple
                or len(self.act_hist) != self.step_t or len(self.prop_hist) != self.step_t + 1):
            raise ValueError("Expected t issued actions and t+1 measured prop18 samples")
        for series, shape in ((self.prop_hist, (18,)), (self.act_hist, (7,)), ((self.prop18,), (18,))):
            if any(type(x) is not np.ndarray or x.dtype != np.float32 or x.shape != shape
                   or not np.isfinite(x).all() for x in series):
                raise ValueError(f"Expected finite float32 measurements with shape {shape}")
        if not np.array_equal(self.prop18, self.prop_hist[-1]):
            raise ValueError("prop18 must match the latest history sample")

    @property
    def tcp_xyz(self) -> F32:
        return self.prop18[7:10]

    @property
    def finger_gap_m(self) -> float:
        return float(self.prop18[16]) - float(self.prop18[17])

    @property
    def jaw_cmd(self) -> float:
        return float(self.act_hist[-1][6]) if self.act_hist else -1.0


@dataclass(frozen=True, slots=True)
class Anomaly:
    reason: Reason
    policy_steps: int
    closed_streak: int
    recent_net_disp_m: float
    recent_path_len_m: float


class AnomalyDetector:
    def __init__(self, warm_start_steps: int = 0):
        self.warm_start_steps = warm_start_steps

    def detect(self, state: ZeroPrivState) -> Anomaly | None:
        policy_steps = state.step_t - self.warm_start_steps
        closed_streak = 0
        for action in reversed(state.act_hist):
            if action[6] != 1.0:
                break
            closed_streak += 1
        xyz = state.tcp_xyz
        # Include the longest v2 window in telemetry; rules below use their
        # specified 24 or 28 issued intervals.
        tail_28 = np.stack([prop[7:10] for prop in state.prop_hist[-29:]])
        net_disp_28 = float(np.linalg.norm(tail_28[-1] - tail_28[0]))
        path_len_28 = float(np.linalg.norm(np.diff(tail_28, axis=0), axis=1).sum())
        tail_24 = tail_28[-25:]
        net_disp_24 = float(np.linalg.norm(tail_24[-1] - tail_24[0]))
        gap = state.finger_gap_m
        if np.any((xyz < WORKSPACE_MIN) | (xyz > WORKSPACE_MAX)):
            reason = "workspace_drift"
        elif policy_steps < 40:
            return None
        elif (closed_streak >= 22 and gap < .0048 and net_disp_24 < .018
              and xyz[2] < 1.03):
            reason = "empty_grasp"
        elif closed_streak >= 36 and gap >= .0048 and net_disp_24 < .015:
            reason = "hover_place_stall"
        elif (len(state.prop_hist) >= 29
              and (net_disp_28 < .012 or (net_disp_28 < .020 and path_len_28 > .09))):
            reason = "stall_or_oscillation"
        else:
            return None
        return Anomaly(reason, policy_steps, closed_streak, net_disp_28, path_len_28)


def build_candidate_bank(state: ZeroPrivState, policy_chunk: F32) -> F32:
    if policy_chunk.shape != (H, 7):
        raise ValueError(f"Expected one policy chunk with shape ({H}, 7)")
    raw = np.stack([issued_action(row) for row in policy_chunk])
    bank = np.zeros((K, H, 7), dtype=np.float32)
    bank[:5] = raw
    for i, (axis, delta) in enumerate(((0, .28), (0, -.28), (1, .28), (1, -.28)), 1):
        bank[i, :, axis] = np.clip(policy_chunk[:, axis] + delta, -1, 1)

    def move(i, span, x, y, z, jaw):
        bank[i, span, :] = (x, y, z, 0, 0, 0, jaw)

    def steer(prior):
        return np.clip((np.asarray(prior) - state.tcp_xyz) * 2.5, -.35, .35)

    whole, half0, half1 = slice(None), slice(4), slice(4, None)
    move(5, whole, 0, 0, .65, -1)
    bx, by, _ = steer(BOWL_ZONE)
    move(6, whole, bx, by, .55, -1)
    move(7, whole, -.35, .10, .55, -1)
    move(8, whole, .35, .10, .55, -1)
    move(9, whole, 0, -.35, .55, -1)
    move(10, half0, 0, 0, -.40, 1)
    move(10, half1, 0, 0, .35, -1)
    move(11, half0, 0, 0, 0, -1)
    move(11, half1, 0, 0, .55, -1)
    px, py, pz = steer(PLATE_ZONE)
    move(12, half0, px, py, pz, 1)
    move(12, half1, 0, 0, .35, -1)
    move(13, slice(2), 0, 0, -.15, 1)
    move(13, slice(2, None), 0, 0, .70, 1)
    move(14, half0, 0, 0, -.35, -1)
    move(14, half1, 0, 0, .10, 1)
    return bank


@dataclass(frozen=True, slots=True)
class Predictions:
    goal_gap_m: F32        # [K]
    events_4: F32          # [K, 6]
    events_8: F32          # [K, 6]
    tcp_end: F32           # [K, 3]
    tcp_delta: F32         # [K, 3], predicted H8 minus predicted H0
    mean_active_object_disp_m: F32  # [K], excludes hand/finger slots


def _predict_candidates(state: ZeroPrivState, bank: F32) -> Predictions:
    import torch
    from exwm_core.model.predictor_v9 import CommandBatch
    from exwm_tcc.entity_fix import patch_joint_entity_attn

    device = state.root.latent.values.device
    u = torch.from_numpy(bank[None]).to(device=device)
    ticks = torch.full((1, K, H), 50_000_000, device=device, dtype=torch.int64)
    query = CommandBatch.from_ns(u, ticks)
    with torch.no_grad(), patch_joint_entity_attn(
        state.net, **getattr(state.net, "_joint_entity_fix", {"mode": "none"})
    ):
        pred = state.net.forward(state.root, language=state.words_0, query=query,
                                 history=state.past_roots)
        physical = pred.physical
        if physical is None or pred.goal_gap_m is None or (physical.batch, physical.candidates) != (1, K):
            raise ValueError("Expected one root and 15 commanded EX-WM branches")
        code_4, code_8 = (physical.code(h)["blocks"] for h in (4, 8))
        end = code_8["SCENE"]["origin_world_m"][0, :, HAND]
        delta = physical.states[H].physical.origin_ref - physical.states[0].physical.origin_ref
        active = physical.root.snapshot.fixed.existence_logits[:, :HAND].sigmoid() >= .5
        disp = delta[:, :HAND].norm(dim=-1).masked_fill(~active, 0)
        mean_object_disp = disp.sum(dim=-1) / active.sum(dim=-1).clamp_min(1)
        tensors = (pred.goal_gap_m[0], code_4["CONTACT"]["global_probability"][0],
                   code_8["CONTACT"]["global_probability"][0], end, delta[:, HAND], mean_object_disp)
        arrays = tuple(x.detach().float().cpu().numpy() for x in tensors)
    shapes = ((K,), (K, 6), (K, 6), (K, 3), (K, 3), (K,))
    if any(x.shape != shape or not np.isfinite(x).all() for x, shape in zip(arrays, shapes, strict=True)):
        raise FloatingPointError("Invalid EX-WM candidate predictions")
    return Predictions(*arrays)


@dataclass(frozen=True, slots=True)
class CandidateRanking:
    actions: F32
    predictions: Predictions
    ranked_ids: tuple[int, ...]

    @property
    def best_id(self) -> int:
        return self.ranked_ids[0]


def _workspace_violation(xyz):
    return np.linalg.norm(xyz - np.clip(xyz, WORKSPACE_MIN, WORKSPACE_MAX), axis=-1)


def select_wm_candidate(
    state: ZeroPrivState, policy_chunk: F32, anomaly: Anomaly,
) -> CandidateRanking:
    """Rank one vectorized forward pass; no measured object positions or outcomes."""
    bank = build_candidate_bank(state, policy_chunk)
    pred = _predict_candidates(state, bank)
    gaps = pred.goal_gap_m
    motion = np.linalg.norm(pred.tcp_delta, axis=-1)
    outside = _workspace_violation(pred.tcp_end)
    events = np.maximum(pred.events_4, pred.events_8)
    norm_goal_gap = (gaps - gaps.min()) / max(float(np.ptp(gaps)), 1e-8)
    score = -norm_goal_gap
    allowed = np.ones(K, dtype=bool)
    if anomaly.reason in ("empty_grasp", "workspace_drift"):
        allowed[:] = False
        allowed[[5, 6, 7, 9]] = True
        score += .15 * motion
    elif anomaly.reason == "hover_place_stall":
        allowed[:] = False
        allowed[[10, 11, 12]] = True
        score += .35 * (events[:, 5] + events[:, 3])
    elif anomaly.reason == "stall_or_oscillation":
        if (anomaly.closed_streak >= 20 and state.finger_gap_m >= .0048
                and state.tcp_xyz[0] > -.01):
            allowed[:] = False
            allowed[[10, 11, 12]] = True
            score += .35 * (events[:, 5] + events[:, 3])
        elif anomaly.closed_streak >= 16 and state.finger_gap_m < .0052:
            allowed[:] = False
            allowed[[5, 6, 7, 9]] = True
            score += .15 * motion
        else:
            allowed[:] = False
            allowed[[*range(1, 10), 13, 14]] = True
            score += .25 * np.maximum(events[:, 1], events[:, 5]) + .15 * np.minimum(motion, .12)
        allowed[0] = False
    else:
        raise ValueError(f"Unknown anomaly: {anomaly.reason}")
    if np.any(allowed & (outside == 0)):
        allowed &= outside == 0
    ranked = tuple(sorted(map(int, np.flatnonzero(allowed)), key=lambda i: (-score[i], i)))
    return CandidateRanking(bank, pred, ranked)


def build_llm_payload(state: ZeroPrivState, anomaly: Anomaly, ranking: CandidateRanking) -> dict:
    pred = ranking.predictions
    events = np.maximum(pred.events_4, pred.events_8)
    # Keep policy_raw available while reserving the other slots for recovery
    # candidates that match the observed trigger context.
    if anomaly.reason in ("empty_grasp", "workspace_drift"):
        recovery_ids = (5, 6, 7, 9)
    elif anomaly.reason == "hover_place_stall":
        recovery_ids = (10, 11, 12)
    elif (anomaly.closed_streak >= 20 and state.finger_gap_m >= .0048
          and state.tcp_xyz[0] > -.01):
        recovery_ids = (10, 11, 12)
    elif anomaly.closed_streak >= 16 and state.finger_gap_m < .0052:
        recovery_ids = (5, 6, 7, 9)
    else:
        recovery_ids = (1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14)
    ranked = list(ranking.ranked_ids)
    selected = [i for i in ranked if i in recovery_ids][:7]
    selected.extend(i for i in recovery_ids if i not in selected)
    selected = [i for i in selected if i != 0][:7]
    candidate_ids = [0, *selected]
    payload = {
        "step_t": state.step_t, "policy_steps": anomaly.policy_steps,
        "trigger_reason": anomaly.reason, "tcp_xyz": state.tcp_xyz.tolist(),
        "finger_gap_m": state.finger_gap_m, "closed_streak": anomaly.closed_streak,
        "recent_net_disp_m": anomaly.recent_net_disp_m, "recent_path_len_m": anomaly.recent_path_len_m,
        "tcp_history_tail": [prop[7:10].tolist() for prop in state.prop_hist[-6:]],
        "wm_candidates": [
            {"id": i, "name": CANDIDATE_NAMES[i], "goal_gap_m": float(pred.goal_gap_m[i]),
             "p_bilateral": float(events[i, 1]), "p_release": float(events[i, 3]),
             "p_plate_contact": float(events[i, 5]), "pred_tcp_end": pred.tcp_end[i].tolist(),
             "jaw_pattern": ranking.actions[i, :, 6].astype(int).tolist()}
            for i in candidate_ids[:8]
        ],
    }
    validate_payload(payload)
    return payload





class SlowThinker:
    """Episode-local budgets. All live inputs to maybe_intervene are observation-derived."""
    def __init__(self, args, warm: int):
        self.mode = args.slowthink_mode
        self.detector = AnomalyDetector(warm)
        self.wm_cooldown = args.wm_cooldown
        self.llm_cooldown = args.llm_cooldown
        self.max_wm_triggers = args.max_wm_triggers
        self.max_llm_calls = args.max_llm_calls_per_ep
        self.url = args.external_http_url
        self.timeout = args.external_http_timeout
        self.triggers = []
        self.llm_calls = 0
        self.wm_latency_s = self.llm_latency_s = 0.0
        self.last_wm = -self.wm_cooldown
        self.last_llm = -self.llm_cooldown

    def maybe_intervene(self, state: ZeroPrivState, policy_chunk: F32) -> F32 | None:
        t = state.step_t
        if (self.mode == "none" or len(self.triggers) >= self.max_wm_triggers
                or t - self.last_wm < self.wm_cooldown):
            return None
        anomaly = self.detector.detect(state)
        if anomaly is None:
            return None
        start = perf_counter()
        ranking = select_wm_candidate(state, policy_chunk, anomaly)
        wm_latency = perf_counter() - start
        self.wm_latency_s += wm_latency
        self.last_wm = t
        chosen, horizon = ranking.best_id, H
        event = {"step_t": t, "policy_steps": anomaly.policy_steps, "trigger_reason": anomaly.reason,
                 "wm_latency_s": wm_latency, "wm_best_id": chosen,
                 "pred_mean_active_object_disp_m": float(ranking.predictions.mean_active_object_disp_m[chosen]),
                 "llm_called": False, "llm_fallback": False, "llm_latency_s": 0.0}
        if (self.mode == "external_http" and self.llm_calls < self.max_llm_calls
                and t - self.last_llm >= self.llm_cooldown):
            try:
                payload = build_llm_payload(state, anomaly, ranking)
            except (ValueError, TypeError, LookupError, OverflowError, RecursionError) as exc:
                event["llm_fallback"] = True
                event["llm_fallback_reason"] = f"request:{type(exc).__name__}"
            else:
                self.llm_calls += 1
                self.last_llm = t
                event["llm_called"] = True
                start = perf_counter()
                try:
                    diagnosis, chosen, horizon = post_external_selector(self.url, payload, self.timeout)
                    event["diagnosis"] = diagnosis
                except (OSError, ValueError, http.client.HTTPException, RecursionError) as exc:
                    event["llm_fallback"] = True
                    event["llm_fallback_reason"] = f"selector:{type(exc).__name__}"
                event["llm_latency_s"] = perf_counter() - start
                self.llm_latency_s += event["llm_latency_s"]
        event.update(chosen_candidate_id=chosen, chosen_candidate=CANDIDATE_NAMES[chosen],
                     override_steps=horizon)
        self.triggers.append(event)
        return ranking.actions[chosen, :horizon]

    def report(self) -> dict:
        return {"triggers": self.triggers, "llm_calls": self.llm_calls,
                "wm_latency_s": self.wm_latency_s, "llm_latency_s": self.llm_latency_s}


class Milestones(baseline.Milestones):
    """Evaluation-only simulator data. The driver receives only a stop flag and reports."""

    def __init__(self, obs: dict, warm: int):
        self.initial_metrics = self.final_metrics = obs["metrics"]
        super().__init__(self.initial_metrics["bowl_pos"][2])
        self.warm_end_metrics = None
        self.reward = 0.0
        self.done = False
        if warm == 0:
            self.update(self.initial_metrics)

    def observe_step(self, obs: dict, t: int, warm: int) -> None:
        self.final_metrics = obs["metrics"]
        self.reward += obs["reward"]
        self.done = obs["done"]
        if t == warm - 1:
            self.warm_end_metrics = self.final_metrics
        if t >= warm - 1:
            self.update(self.final_metrics)

    @property
    def ended(self) -> bool:
        return self.success or self.done

    def report(self) -> dict:
        return {**self.stages(), "done": self.done, "success": self.success, "return": self.reward,
                "termination": "success" if self.success else "done" if self.done else "max_steps",
                "initial_metrics": self.initial_metrics, "warm_start_end_metrics": self.warm_end_metrics,
                "final_metrics": self.final_metrics, "min_tcp_to_bowl_m": self.min_tcp_to_bowl_m,
                "max_bowl_lift_m": self.max_bowl_lift_m, "min_bowl_to_plate_xy_m": self.min_bowl_to_plate_xy_m,
                "bilateral_bowl_contact": self.bilateral_bowl_contact}


def _rollout(args, sim, ep, init_state, mode, net, world, ds, words_0, device, video_path,
             gt_actions=None):
    """Preserve the System-1 planning clock; interventions replace only issued actions."""
    from exwm_core.bridge.routes import observed
    from exwm_core.model.decoder import SampleKey
    from ..entity_fix import patch_joint_entity_attn

    warm = 0 if ep.fold.startswith("ood_") else args.warm_start_steps
    if warm and (gt_actions is None or len(gt_actions) < warm):
        raise ValueError(f"{ep.demo} has fewer than {warm} GT actions for warm start")
    obs = sim.call("reset", init_state=init_state.tolist(), seed=args.seed)
    milestones = Milestones(obs, warm)
    thinker = SlowThinker(args, warm)
    if video_path is not None:
        sim.call("video_start", path=str(video_path), mode=mode, demo=ep.demo)
        sim.call("video_frame", step=0, stage=milestones.stage_number())

    rgb_hist, prop_hist, act_hist, roots = [], [], [], {}
    chunk, override = None, None
    override_start = 0
    ensemble = {}
    k = args.replan_every
    steps = 0
    for t in range(args.max_steps):
        if milestones.ended:
            break
        rgb_hist.append(unpack_array(obs["rgb"], baseline.RGB_SHAPE, np.uint8))
        prop_hist.append(unpack_array(obs["prop18"], (18,), np.float32))
        in_warm = t < warm
        plan_now = not in_warm and (t - warm) % k == 0
        needed_as_history = (t + 2 >= warm) and (t + 2 < args.max_steps) and ((t + 2 - warm) % k == 0)
        if plan_now or needed_as_history:
            key = SampleKey(ep.parent, 0, f"{ep.uid}@{16 + t}", "observed", 0,
                            "D293_OSC", "world", (0, 1), "LIBERO_Spatial_v1")
            window = baseline._window(rgb_hist, prop_hist, act_hist, t, device)
            _, root, _ = observed(world, window, (key,), decode=False)
            root = ds.bank.calibrate(root)
            if needed_as_history or (warm == 0 and t == 0):
                roots[t] = root
        if in_warm:
            action = issued_action(gt_actions[t])
        else:
            if override is not None and t - override_start >= len(override):
                override = None
            if plan_now:
                with patch_joint_entity_attn(net, **getattr(net, "_joint_entity_fix", {"mode": "none"})):
                    past = baseline._root_history(roots, ep, t)
                    chunk = net.action_only(root, words_0, past)
                if tuple(chunk.shape) != (1, H, 7):
                    raise ValueError(f"Expected action chunk [1, 8, 7], got {tuple(chunk.shape)}")
                chunk = chunk[0].float().cpu().numpy()
                if args.ensemble_alpha > 0 and k < H:
                    start = t - warm
                    for offset, prediction in enumerate(chunk):
                        ensemble.setdefault(start + offset, []).append((start, prediction.copy()))
                if args.slowthink_mode != "none" and override is None and t - warm >= 16:
                    state = ZeroPrivState(prop_hist[-1], tuple(act_hist), tuple(prop_hist),
                                          root, past, net, words_0, t)
                    override = thinker.maybe_intervene(state, chunk)
                    if override is not None:
                        override_start = t
                        ensemble.clear()
            if override is not None:
                action = issued_action(override[t - override_start])
            elif args.ensemble_alpha > 0 and k < H:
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
        milestones.observe_step(obs, t, warm)
        if video_path is not None:
            sim.call("video_frame", step=steps, stage=milestones.stage_number())

    if video_path is not None:
        sim.call("video_end")
    return {**baseline._identity(ep), **milestones.report(), "steps": steps, "warm_start_steps": warm,
            "video": str(video_path) if video_path is not None else None, **thinker.report()}


def _extra_resets(path: Path, task_uid: str, dataset: Path, hdf5: Path | None,
                  demos) -> dict[str, F32]:
    from .leak_guard import ValLeakGuard

    guard = ValLeakGuard(dataset, hdf5)
    train_parents = {str(row["parent_id"]) for row in guard.manifest.get("episodes", ())
                     if int(row.get("task_idx", -1)) == 0 and str(row["parent_id"]) in guard.train_parent_ids}
    train_states = []
    for parent in sorted(train_parents):
        demo = parent.rsplit("::", 1)[-1]
        if demo in demos:
            train_states.append(np.asarray(demos[demo]["states"][0], dtype="<f8"))
    if len(train_states) != 40:
        raise ValueError(f"OOD reset audit requires all 40 Task 0 training states; found {len(train_states)}")
    train_states = np.stack(train_states)
    with np.load(path, allow_pickle=False) as data:
        states = np.asarray(data["init_states"], dtype="<f8")
        if "task_uid" in data and str(data["task_uid"].item()) != task_uid:
            raise ValueError("Extra resets were generated for a different task")
        parents = data["parent_ids"].tolist() if "parent_ids" in data else None
    if states.ndim != 2 or not (states.shape[0] and states.shape[1] > 1) or not np.isfinite(states).all():
        raise ValueError("Expected a nonempty finite [N,D] array named init_states")
    if parents is None:
        parents = [f"ood_random::{i:05d}" for i in range(len(states))]
    if (not isinstance(parents, list) or len(parents) != len(states)
            or any(not isinstance(p, str) or not p or "@" in p for p in parents)
            or len(set(parents)) != len(parents) or len(np.unique(states[:, 1:], axis=0)) != len(states)):
        raise ValueError("Extra resets must have distinct states and parent IDs")
    if set(parents) & (train_parents | guard.val_parent_ids):
        raise ValueError("OOD reset parent ID overlaps a known train or validation parent")
    for parent, state in zip(parents, states, strict=True):
        guard.check_candidate(parent, state)
        if np.linalg.norm(train_states[:, 1:] - state[None, 1:], axis=1).min() < 1e-4:
            raise ValueError(f"OOD reset {parent!r} is near a Task 0 train_40 state")
    return dict(zip(parents, states, strict=True))


def _slowthink_summary(rows, mode):
    triggers = [event for row in rows for event in row["triggers"]]
    n = len(rows)
    return {"mode": mode, "mean_triggers_per_ep": len(triggers) / n,
            "mean_llm_calls_per_ep": sum(row["llm_calls"] for row in rows) / n,
            "fallback_count": sum(event["llm_fallback"] for event in triggers),
            "fallback_reason_counts": dict(Counter(
                event["llm_fallback_reason"] for event in triggers if event["llm_fallback"])),
            "mean_wm_latency_s_per_ep": sum(row["wm_latency_s"] for row in rows) / n,
            "mean_llm_latency_s_per_ep": sum(row["llm_latency_s"] for row in rows) / n,
            "trigger_reason_counts": dict(Counter(e["trigger_reason"] for e in triggers)),
            "chosen_candidate_counts": dict(Counter(e["chosen_candidate"] for e in triggers))}


def _summary(rows, ood_fold):
    result = baseline._summaries(rows)
    if ood_fold is not None:
        cohort = [row for row in rows if row["split"] == ood_fold]
        n = len(cohort)
        result[ood_fold] = {"total": n, "mean_steps": sum(r["steps"] for r in cohort) / n}
        for stage in baseline.STAGES:
            count = sum(r[stage] for r in cohort)
            result[ood_fold][stage] = {"count": count, "rate": count / n}
    return result


def _evaluate(args, sim, demos, episodes, manifest_path):
    import torch
    from ..dataset import LiberoDataset
    from ..eval_fast import _check_head
    from ..train_fast import (
        TaskTable, _configure_precision, _install_head, _load, _make_joint,
        _set_center, _world, _world_state,
    )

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
        from ..entity_fix import patch_dynamics_entity_attn
        runtime_patch = patch_dynamics_entity_attn(world.predictor, **dyn_fix)
        runtime_patch.__enter__()
        world._entity_fix_patch = runtime_patch
    baseline._verify_world(world, device)
    words = TaskTable(ds, args.text_dir, device)
    words_0 = words.cls(words.values[:1], words.valid[:1], words.captions[:1])

    initial_states = {ep.uid: np.asarray(demos[ep.demo]["states"][0], dtype="<f8") for ep in episodes}
    gt_actions = ({ep.uid: np.asarray(demos[ep.demo]["actions"], dtype=np.float32) for ep in episodes}
                  if args.warm_start_steps > 0 else {})
    ood_fold = None
    if args.extra_init_states is not None:
        extra = _extra_resets(args.extra_init_states, args.task_uid, args.dataset, args.hdf5, demos)
        ood_fold = f"ood_{len(extra)}"
        paired = np.stack(list(initial_states.values())) if initial_states else None
        reference_shape = (paired.shape[1:] if paired is not None else
                           np.asarray(demos[next(iter(demos.keys()))]["states"][0]).shape)
        known_parents = {ep.parent for ep in episodes}
        episodes = list(episodes)
        for i, (parent, state) in enumerate(extra.items()):
            if (state.shape != tuple(reference_shape) or parent in known_parents
                    or (paired is not None
                        and np.any(np.linalg.norm(paired[:, 1:] - state[None, 1:], axis=1) < 1e-4))):
                raise ValueError(f"OOD reset {parent!r} is incompatible with or overlaps the paired cohort")
            uid = f"{args.task_uid}::ood::{i:05d}"
            episodes.append(baseline.Episode(uid, parent, f"ood_{i:05d}", ood_fold, -1))
            initial_states[uid] = state
    pairs = [{**baseline._identity(ep),
              "init_state_sha256": hashlib.sha256(initial_states[ep.uid].tobytes()).hexdigest()}
             for ep in episodes]

    mode, path = args.mode, args.head
    blob = _load(path)
    _check_head(ds, blob, words, dyn_sha, dyn_state)
    net = _make_joint(world, ds, device, mode, words, blob["meta"]["seed"])
    _install_head(net, blob)
    _set_center(net.physics, ds)
    net._joint_entity_fix = blob.get("meta", {}).get("joint_entity_fix", {})
    net._dyn_entity_fix = blob.get("meta", {}).get("dyn_entity_fix") or dyn_fix
    net.eval().requires_grad_(False)

    rows = []
    videos = 0
    with torch.no_grad():
        for ep in episodes:
            video_path = None
            if ep.fold.startswith("val_") and videos < args.save_videos:
                video_path = safe_output_path(args.video_dir / f"{mode}_{ep.demo}.mp4",
                                              output_dir=args.video_dir)
                videos += 1
            row = _rollout(args, sim, ep, initial_states[ep.uid], mode, net, world, ds,
                           words_0, device, video_path, gt_actions.get(ep.uid))
            rows.append(row)
            print(f"{mode}/{args.slowthink_mode} {ep.fold} {ep.demo}: "
                  f"{row['steps']} steps, {row['termination']}", flush=True)
    result = {"kind": "closed_loop", "mode": mode, "pairs": pairs, "episodes": rows,
              "summary": _summary(rows, ood_fold), "slowthink_summary": _slowthink_summary(rows, args.slowthink_mode),
              "dynamics_sha256": dyn_sha, "replan_every": args.replan_every,
              "warm_start_steps": args.warm_start_steps, "task_idx": 0,
              "val_count": args.val_count, "train_count": args.train_count, "task_uid": args.task_uid,
              "ensemble_alpha": args.ensemble_alpha, "max_steps": args.max_steps,
              "eval_split": args.eval_split, "seed": args.seed, "dataset_sha256": sha256_file(manifest_path),
              "text_sha256": words.sha256, "bddl_sha256": sha256_file(sim.info["bddl_file"]),
              "head": {"path": str(path), "sha256": sha256_file(path), "step": blob["step"]}}
    if args.extra_init_states is not None:
        result["extra_init_states_sha256"] = sha256_file(args.extra_init_states)
    atomic_write_json(args.out, result)
    print(f"{mode}/{args.slowthink_mode}: wrote {args.out}", flush=True)


def _parser():
    parser = baseline._parser()
    parser.description = __doc__
    parser.add_argument("--slowthink-mode", choices=("none", "wm", "external_http"), default="none")
    parser.add_argument("--extra-init-states", type=Path, help="Append a cold-start OOD NPZ cohort to the paired demos")
    parser.add_argument("--wm-cooldown", type=int, default=20)
    parser.add_argument("--max-wm-triggers", type=int, default=6)
    parser.add_argument("--external-http-url", default="http://127.0.0.1:18765/select")
    parser.add_argument("--external-http-timeout", type=float, default=60)
    parser.add_argument("--llm-cooldown", type=int, default=28)
    parser.add_argument("--max-llm-calls-per-ep", type=int, default=3)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if any(x is None for x in (args.mode, args.head, args.dataset, args.dynamics, args.text_dir)):
        parser.error("Provide --mode, --head, --dataset, --dynamics and --text-dir")
    if (args.task_idx != 0 or args.val_count < 0 or args.train_count < 0
            or (args.val_count == 0 and args.train_count == 0 and args.extra_init_states is None)):
        parser.error("Use Task 0, nonnegative fold counts, and at least one paired or OOD episode")
    baseline.FOLDS.clear()
    if args.val_count:
        baseline.FOLDS[f"val_{args.val_count}"] = ("val", args.val_count)
    if args.train_count:
        baseline.FOLDS[f"train_{args.train_count}"] = ("train", args.train_count)
    if (args.warm_start_steps not in (0, 18) or args.max_steps <= args.warm_start_steps
            or not 1 <= args.replan_every <= H or args.save_videos < 0
            or not 0 <= args.seed < 2**32 or not np.isfinite(args.ensemble_alpha)
            or args.ensemble_alpha < 0):
        parser.error("Invalid planning clock, ensemble weight, seed or warm start (expected 0 or 18)")
    if (min(args.max_wm_triggers, args.wm_cooldown, args.llm_cooldown) < 0
            or not 0 <= args.max_llm_calls_per_ep <= 3
            or any(not np.isfinite(x) or x <= 0 for x in (args.external_http_timeout, args.sim_timeout))):
        parser.error("Invalid cooldown, trigger budget, timeout or external selector call limit (0–3)")
    try:
        args.out = safe_output_path(args.out)
        video_dir = args.video_dir or args.out.parent / f"{args.out.stem}_videos"
        args.video_dir = safe_output_path(video_dir, output_dir=video_dir)
    except ValueError as exc:
        parser.error(str(exc))

    import h5py

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    episodes, source = baseline._select_episodes(
        manifest, False, args.task_idx, args.val_count, args.train_count)
    task = manifest["tasks"][0]
    args.task_uid = str(task["task_uid"])
    if args.bddl_file is None:
        folder = args.libero_src / "libero" / "libero" / "bddl_files" / "libero_spatial"
        stem = source.stem
        instruction = re.sub(r"[^a-z0-9]+", "_", str(task.get("instruction", "")).lower()).strip("_")
        matches = [p for p in folder.glob("*.bddl")
                   if args.task_uid.lower() in p.stem.lower() or p.stem.lower() == stem.lower()
                   or p.stem.lower() in stem.lower() or stem.lower() in p.stem.lower()
                   or p.stem.lower() == instruction]
        if len(matches) == 1:
            args.bddl_file = matches[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".slowthink-sim-", dir=args.out.parent) as scratch:
        # The existing worker reads the parent environment when it launches.
        from unittest.mock import patch
        with patch.dict(os.environ, {"TMPDIR": scratch, "TMP": scratch, "TEMP": scratch,
                                     "PYTHONDONTWRITEBYTECODE": "1"}):
            with h5py.File(args.hdf5 or source, "r") as h5, baseline.SimWorker(args) as sim:
                _evaluate(args, sim, h5["data"], episodes, manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
