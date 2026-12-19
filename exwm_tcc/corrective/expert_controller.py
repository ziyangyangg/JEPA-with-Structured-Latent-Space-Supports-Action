"""Privileged, offline-only geometric recovery controller for LIBERO Spatial T0."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class ExpertParams:
    rim_offset: tuple[float, float, float] = (-0.008, -0.041, 0.018)
    jitter_xy: bool = False
    kp_xyz: float = 16.0
    max_xyz: tuple[float, float, float] = (0.92, 0.85, 0.92)
    rate_limit: float = 0.35
    grasp_steps: int = 8
    lift_verify_steps: int = 12
    release_steps: int = 10
    max_retries: int = 3
    max_steps: int = 280
    xy_tolerance: float = 0.015
    descend_tolerance: float = 0.012


class Task0RecoveryExpert:
    PHASES = ("RETRACT", "APPROACH_ABOVE", "DESCEND", "GRASP", "LIFT", "TRANSFER", "LOWER", "RELEASE", "DONE", "FAILED")

    def __init__(self, env, params: ExpertParams | None = None, rng: np.random.Generator | None = None,
                 *, start_phase: str = "APPROACH_ABOVE", force_retract: bool = False):
        if start_phase not in ("APPROACH_ABOVE", "RETRACT"):
            raise ValueError(f"Invalid start phase: {start_phase}")
        self.env = env
        self.params = params or ExpertParams()
        self.rng = rng or np.random.default_rng()
        self.mj = __import__("mujoco")
        self.model = getattr(env.sim.model, "_model", env.sim.model)
        self.data = getattr(env.sim.data, "_data", env.sim.data)
        self.site = self._id(self.mj.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
        self.left = self._id(self.mj.mjtObj.mjOBJ_BODY, "gripper0_leftfinger")
        self.right = self._id(self.mj.mjtObj.mjOBJ_BODY, "gripper0_rightfinger")
        self.bowl = self._goal_body(r"(?:akita_)?black_bowl")
        self.plate = self._goal_body("plate", fallback="plate_1_main")
        self.phase = ""
        self.phase_history: list[str] = []
        self.retries = 0
        self.bilateral_steps = 0
        self.max_bowl_lift_m = 0.0
        self.min_bowl_to_plate_xy_m = float("inf")
        self.success_step: int | None = None
        self.fail_reason: str | None = None
        self.step_count = 0
        self._phase_steps = 0
        self._last_u = np.zeros(3, dtype=np.float64)
        self._last_jaw = -1
        self._post_success_steps = 0
        bowl_z = float(self.data.xpos[self.bowl, 2])
        self._settled_bowl_z = .898 if bowl_z > .92 else bowl_z
        self._home_rot = self._tcp_rot().copy()
        self._rim_offset = np.asarray(self.params.rim_offset, dtype=np.float64)
        if self.params.jitter_xy:
            self._rim_offset[:2] += self.rng.uniform(-0.005, 0.005, 2)
        self.sync_after_perturbation(force_retract=force_retract or start_phase == "RETRACT")

    def _id(self, kind, name):
        value = int(self.mj.mj_name2id(self.model, kind, name))
        if value < 0: raise ValueError(f"MuJoCo model is missing {name}")
        return value

    def _goal_body(self, pattern, fallback=None):
        import re
        def names(v):
            if isinstance(v, str): yield v
            elif isinstance(v, dict):
                for x in v.values(): yield from names(x)
            elif isinstance(v, (tuple, list)):
                for x in v: yield from names(x)
        goal = self.env.env.parsed_problem.get("goal_state", ())
        selected = {re.sub("_main$", "", n) + "_main" for n in names(goal)
                    if re.fullmatch(pattern + r"_\d+(?:_main)?", n)}
        if not selected and fallback: selected.add(fallback)
        if len(selected) != 1: raise ValueError(f"Cannot bind {pattern} from BDDL goal_state {goal!r}")
        return self._id(self.mj.mjtObj.mjOBJ_BODY, selected.pop())

    def _tcp_pos(self): return np.asarray(self.data.site_xpos[self.site], dtype=np.float64).copy()
    def _tcp_rot(self): return np.asarray(self.data.site_xmat[self.site], dtype=np.float64).reshape(3, 3).copy()
    def _bowl_pos(self): return np.asarray(self.data.xpos[self.bowl], dtype=np.float64).copy()
    def _plate_pos(self): return np.asarray(self.data.xpos[self.plate], dtype=np.float64).copy()
    def _finger_contacts(self):
        hits = set(); geom_body = self.model.geom_bodyid
        for i in range(self.data.ncon):
            c = self.data.contact[i]; a, b = int(geom_body[c.geom1]), int(geom_body[c.geom2])
            if a == self.bowl: hits.add(b)
            if b == self.bowl: hits.add(a)
        return hits.intersection((self.left, self.right))

    @property
    def finger_gap(self): return float(self.data.qpos[7] - self.data.qpos[8])

    def _update_settled_height(self, bowl_z, finger_contacts):
        if not finger_contacts and bowl_z < .92 and (self._last_jaw < 0 or self.step_count <= 5):
            self._settled_bowl_z = min(self._settled_bowl_z, float(bowl_z))

    def sync_after_perturbation(self, *, force_retract: bool = False):
        """Resume from the live pose and clear the OSC rate limiter history."""
        tcp, bowl = self._tcp_pos(), self._bowl_pos()
        self._update_settled_height(bowl[2], self._finger_contacts())
        self._last_u.fill(0)
        self._post_success_steps = 0
        if force_retract:
            phase = "RETRACT"
        elif self.phase == "TRANSFER" and bowl[2] - self._settled_bowl_z >= .025:
            phase = "TRANSFER"
        else:
            phase = "RETRACT" if tcp[2] < bowl[2] + .11 else "APPROACH_ABOVE"
        self._set_phase(phase, restart=True)

    def _set_phase(self, phase, *, restart=False):
        if phase == self.phase and not restart:
            return
        if phase != self.phase:
            self.phase_history.append(phase)
        self.phase, self._phase_steps = phase, 0
        if phase == "RETRACT":
            tcp_z, bowl_z = self._tcp_pos()[2], self._bowl_pos()[2]
            self._retract_z = min(1.15, max(tcp_z + .08, bowl_z + .14))
        elif phase == "LIFT":
            self._lift_xy = self._tcp_pos()[:2]
        elif phase == "RELEASE":
            self._release_pose = self._tcp_pos()
            self._last_u.fill(0)
            self._post_success_steps = 0

    def _control(self, target, jaw):
        tcp = self._tcp_pos(); err = np.asarray(target) - tcp
        u = np.clip(self.params.kp_xyz * err, -np.asarray(self.params.max_xyz), np.asarray(self.params.max_xyz))
        u = np.clip(u, self._last_u - self.params.rate_limit, self._last_u + self.params.rate_limit)
        self._last_u = u
        self._last_jaw = jaw
        R = self._tcp_rot(); rot = .5 * (np.cross(R[:, 0], self._home_rot[:, 0]) + np.cross(R[:, 1], self._home_rot[:, 1]) + np.cross(R[:, 2], self._home_rot[:, 2]))
        rot = np.clip(rot, [-.08, -.12, -.12], [.08, .12, .12])
        return np.r_[u, rot, jaw].astype(np.float32)

    def _transition_retry(self, reason):
        if self.retries < self.params.max_retries:
            self.retries += 1
            self._set_phase("RETRACT")
        else:
            self.fail_reason = reason
            self._set_phase("FAILED")
        return self._retract_action(self._tcp_pos()) if self.phase == "RETRACT" else self._open_idle()

    @staticmethod
    def _open_idle():
        return np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)

    def _retract_action(self, tcp):
        target = tcp.copy()
        if tcp[2] >= self._retract_z - .012 or self._phase_steps >= 12:
            self._set_phase("APPROACH_ABOVE")
        else:
            target[2] = self._retract_z
        return self._control(target, -1)

    def next_action(self):
        """Return one normalized 7D OSC action; call after every environment step."""
        if self.phase in ("DONE", "FAILED"):
            return self._open_idle()
        self.step_count += 1
        self._phase_steps += 1
        p = self.params
        tcp, bowl, plate = self._tcp_pos(), self._bowl_pos(), self._plate_pos()
        contacts = self._finger_contacts()
        self._update_settled_height(bowl[2], contacts)
        bowl_lift = float(bowl[2] - self._settled_bowl_z)
        # The reset bowl can be suspended above the table before grasping starts.
        if self._last_jaw > 0 or self.phase in ("LIFT", "TRANSFER", "LOWER", "RELEASE"):
            self.max_bowl_lift_m = max(self.max_bowl_lift_m, bowl_lift)
        xy_dist = float(np.linalg.norm(bowl[:2] - plate[:2]))
        self.min_bowl_to_plate_xy_m = min(self.min_bowl_to_plate_xy_m, xy_dist)
        self.bilateral_steps += int(len(contacts) == 2)
        success = bool(self.env.check_success())
        if success:
            if self.success_step is None:
                self.success_step = self.step_count
            if self.phase != "RELEASE":
                self._set_phase("RELEASE")
                self._phase_steps = 1
            if self._post_success_steps >= 4:
                self._set_phase("DONE")
                return self._open_idle()
        if self.step_count >= p.max_steps:
            self.fail_reason = "max_steps"
            self._set_phase("FAILED")
            return self._open_idle()
        grasp = bowl + self._rim_offset
        if self.phase == "RETRACT":
            return self._retract_action(tcp)
        if self.phase == "APPROACH_ABOVE":
            target = grasp + [0, 0, .10]
            if np.linalg.norm(target[:2] - tcp[:2]) < p.xy_tolerance and abs(target[2] - tcp[2]) < p.descend_tolerance:
                self._set_phase("DESCEND")
            return self._control(target, -1)
        if self.phase == "DESCEND":
            if np.linalg.norm(grasp - tcp) < p.descend_tolerance:
                self._set_phase("GRASP")
            return self._control(grasp, -1)
        if self.phase == "GRASP":
            if self._phase_steps >= p.grasp_steps:
                self._set_phase("LIFT")
            return self._control(grasp + [0, 0, -.005], 1)
        if self.phase == "LIFT":
            lift_height = self._settled_bowl_z + .14
            timed_out = self._phase_steps >= 18
            verify = self._phase_steps >= p.lift_verify_steps or tcp[2] >= self._settled_bowl_z + .13 or timed_out
            empty_early = self._phase_steps >= 10 and bowl_lift < .022
            if empty_early or (verify and bowl_lift < .025):
                return self._transition_retry("grasp_not_verified")
            # Give a marginal lift until the timeout to clear the 30 mm threshold.
            if timed_out or (verify and bowl_lift >= .030 and tcp[2] >= lift_height):
                self._set_phase("TRANSFER")
            return self._control(np.r_[self._lift_xy, lift_height + .01], 1)
        if self.phase == "TRANSFER":
            offset = np.clip(tcp[:2] - bowl[:2], -.06, .06)
            target = np.r_[plate[:2] + offset, max(plate[2] + .13, self._settled_bowl_z + .14)]
            if bowl_lift < .025 and xy_dist > .06:
                return self._transition_retry("bowl_slipped_during_transfer")
            if (xy_dist < .020 and np.linalg.norm(target[:2] - tcp[:2]) < p.xy_tolerance
                    and abs(target[2] - tcp[2]) < p.descend_tolerance):
                self._set_phase("LOWER")
            return self._control(target, 1)
        if self.phase == "LOWER":
            if bowl[2] <= plate[2] + .025 or tcp[2] <= plate[2] + .045 or self._phase_steps >= 22:
                self._set_phase("RELEASE")
                self._phase_steps = 1
            else:
                offset = np.clip(tcp[:2] - bowl[:2], -.06, .06)
                return self._control(np.r_[plate[:2] + offset, plate[2] + .032], 1)
        if self.phase == "RELEASE":
            if success:
                self._post_success_steps += 1
            else:
                self._post_success_steps = 0
                if self._phase_steps >= max(18, p.release_steps):
                    return self._transition_retry("placement_not_verified")
            target = self._release_pose.copy()
            if self._phase_steps > 4:
                target[2] = max(target[2], plate[2] + .12)
            return self._control(target, -1)
        return self._open_idle()

    def diagnostics(self):
        return {"phase_history": list(self.phase_history), "retries": self.retries,
                "bilateral_steps": self.bilateral_steps, "max_bowl_lift_m": self.max_bowl_lift_m,
                "min_bowl_to_plate_xy_m": self.min_bowl_to_plate_xy_m,
                "success_step": self.success_step, "fail_reason": self.fail_reason,
                "phase": self.phase, "steps": self.step_count, "params": asdict(self.params)}
