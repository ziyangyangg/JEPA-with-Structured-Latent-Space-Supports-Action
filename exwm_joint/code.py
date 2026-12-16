"""Typed, differentiable World Code. No prediction is a measured execution receipt."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from exwm_core.model.predictor import StepRoot
from exwm_core.model.predictor_linear import TangentMap
from exwm_core.model.predictor_supervision import D293_EVENTS, L3_EVENTS
from exwm_core.model.predictor_v9 import (
    IntervalCode,
    RigidReadout,
    Rollout,
    WorldState,
)

BLOCKS = (
    "SCENE",
    "RELATE",
    "DYNAMICS",
    "INTENT",
    "OSC",
    "EXECUTE",
    "EFFECT",
    "CONTACT",
)


def osc_tokens(u: Tensor) -> Tensor:
    """Match WC1's seven discrete action slots. Keep u for continuous computations."""
    if (
        u.shape[-1] != 7
        or not torch.isfinite(u).all()
        or (u.abs() > 1).any()
        or not (u[..., 6].abs() == 1).all()
    ):
        raise ValueError("WC1 expects normalized OSC6 and a binary gripper")
    x = u.detach()[..., :6].double()
    t = torch.round(2048 * x[..., :3].abs())
    r = x[..., 3:]
    r = torch.maximum(torch.round(2048 * r.abs().sqrt()), (r != 0).double())
    z = 2048 + x.sign() * torch.cat((t, r), -1)
    return torch.cat((z, 4097 + (u[..., 6:] > 0).long()), -1).long()


@dataclass(frozen=True)
class World:
    """A single language draft or L distinct commanded futures. H0 is explicit."""

    root: StepRoot
    states: tuple[WorldState, ...]
    events: tuple[IntervalCode, ...]
    batch: int
    candidates: int
    rollout: Rollout | None = None

    @classmethod
    def from_rollout(cls, r):
        """Retain the original CommandBatch and branch layout so directional derivatives use the same operating point."""
        b, candidates = r.query.u.shape[:2]
        return cls(r.root, r.states, r.events, b, candidates, r)

    def __post_init__(self):
        """Require one more state than event intervals and B*K physical keys."""
        if (
            len(self.states) != len(self.events) + 1
            or not self.events
            or len(self.root.snapshot.keys) != self.batch * self.candidates
        ):
            raise ValueError("world clock/branch mismatch")

    @property
    def H(self):
        """Count control intervals, excluding the explicitly stored H0 state."""
        return len(self.events)

    def branches(self, x):
        """Undo the flattened candidate batch [B*K,...] to return [B,K,...] without copying state."""
        return x.unflatten(0, (self.batch, self.candidates))

    def latent(self, h):
        """Return the canonical structured tensor [B,K,32,96] at one boundary in 0..H."""
        if type(h) is not int or not 0 <= h <= self.H:
            raise IndexError(h)
        return self.branches(self.states[h].values(self.root.snapshot.fixed))

    def trajectory(self):
        """[B,L,H+1,19,6,3], metres in the world frame."""
        c = self.root.snapshot.fixed
        return self.branches(
            torch.stack([RigidReadout.from_state(x, c).points for x in self.states], 1)
        )

    def tangent(self, predictor, field="U", **kw):
        """Build a matrix-free suffix derivative from a commanded rollout. Local U directions are [B*K,h,6] for OSC."""
        if self.rollout is None:
            raise ValueError("A goal is not a physical intervention")
        return TangentMap.local(predictor, self.rollout, field, **kw)

    def code(self, h: int):
        """Convert the interval ending at h into eight WC1 blocks. State and relation tensors retain both batch and candidate axes."""
        if type(h) is not int or not 1 <= h <= self.H:
            raise IndexError(h)
        a, b = self.states[h - 1 : h + 1]
        before, after = a.physical, b.physical
        c = self.root.snapshot.fixed
        ra, rb = (RigidReadout.from_state(x, c) for x in (a, b))
        event = self.events[h - 1]
        osc = c.interface == "D293_OSC"
        u = None if self.rollout is None else self.rollout.query.u[:, :, h - 1]
        col = self.branches

        def prob(t):
            """Apply sigmoid to event logits, restore [B,K,...], and preserve missing event families."""
            return None if t is None else col(t.sigmoid())

        def sensed(start, stop):
            """Read a controller slice before the interval and return value, valid and observed masks with shape [B,K,width]."""
            ok = col(before.controller_valid[:, start:stop])
            return {
                "value": col(before.controller[:, start:stop]).masked_fill(
                    ~ok, float("nan")
                ),
                "valid": ok,
                "observed": col(before.controller_observed[:, start:stop]),
            }

        xyz = after.origin_ref
        rot = after.rotation_ref_from_body
        # delta_xyz[i,j] points from i to j in world coordinates, including tool and fingers.
        rel = xyz[:, None] - xyz[:, :, None]
        out = {
            "SCENE": {
                "origin_world_m": col(xyz),
                "R_world_from_body": col(rot),
                "slot_ids": tuple(range(19)),
                "topology_prior_probability": col(c.topology_logits.sigmoid()),
                "rotation_valid": col(b.rotation_ok),
                "existence_probability": col(c.existence_logits.sigmoid()),
                "com_world_m": col(rb.com),
                "attached_world_m": col(rb.points),
            },
            "RELATE": {
                "delta_xyz_world_m": col(rel),
                "R_i_from_j": col(rot[:, :, None].transpose(-1, -2) @ rot[:, None]),
                "delta_v_world_m_s": col(
                    after.velocity_ref[:, None] - after.velocity_ref[:, :, None]
                ),
            },
            "DYNAMICS": {
                "v_origin_world_m_s": col(after.velocity_ref),
                "omega_world_rad_s": col(after.omega_ref),
                "v_com_world_m_s": col(rb.com_velocity),
                "mean_a_origin_world_m_s2": col(
                    (after.velocity_ref - before.velocity_ref) / 0.05
                ),
                "controller_before": sensed(0, 38),
                "q_rad_before": sensed(0, 7) if c.interface != "L3_P" else None,
                "dq_rad_s_before": sensed(9, 16) if c.interface != "L3_P" else None,
                "gripper_m_before": sensed(7, 9)
                if c.interface != "L3_P"
                else sensed(3, 5),
            },
            "INTENT": {"verb": None, "referent": None, "goal_world_m": None},
            "OSC": {
                "u": u if osc else None,
                "tokens": osc_tokens(u) if osc and u is not None else None,
                "native_4d": u if not osc else None,
            },
            "EXECUTE": {
                "osc_goal_world_m": None,
                "osc_R_columns12": None,
                "tau_Nm": None,
                "passive_Nm": None,
                "bias_Nm": None,
                "constraint_Nm": None,
                "pair_impulse_Ns": None,
                "saturation": None,
            },
            "EFFECT": {
                "delta_origin_world_m": col(xyz - before.origin_ref),
                "delta_com_world_m": col(rb.com - ra.com),
                "delta_R_world": col(
                    rot @ before.rotation_ref_from_body.transpose(-1, -2)
                ),
                "delta_points_world_m": col(rb.points - ra.points),
            },
            "CONTACT": {
                "event_names": D293_EVENTS if osc else L3_EVENTS,
                "global_probability": prob(event.global_events),
                "edge_probability": prob(event.edges),
                "dual_probability": prob(event.dual),
                "substep_contacts": None,
            },
        }
        return {
            "schema": "WC1.prediction.v1",
            "port": c.interface,
            "frame": "world",
            "branch_count": self.candidates,
            "source": "goal_prediction" if u is None else "command_prediction",
            "executed": False,
            "start_ns": (h - 1) * 50_000_000,
            "end_ns": h * 50_000_000,
            "blocks": out,
        }

    def export_code(self, h: int):
        """JSON-safe view. Unknown controller coordinates become null with masks."""
        return as_json(self.code(h))


def as_json(value):
    """Convert a tree of tensors to plain Python lists and dictionaries. Reject nonfinite values except where masked as unobserved."""

    def export(x):
        """Recursively encode a leaf or mapping, preserving nulls only at unavailable controller coordinates."""
        if torch.is_tensor(x):
            if not torch.isfinite(x).all():
                raise FloatingPointError("nonfinite Code prediction")
            return x.detach().cpu().tolist()
        if isinstance(x, dict):
            if set(x) == {"valid", "value", "observed"}:
                raw = x["value"].masked_fill(~x["valid"], 0)
                values = export(raw)
                valid = export(x["valid"])
                for row, mask in zip(values, valid, strict=True):
                    for v, m in zip(row, mask, strict=True):
                        for i, ok in enumerate(m):
                            if not ok:
                                v[i] = None
                return {
                    "value": values,
                    "valid": valid,
                    "observed": export(x["observed"]),
                }
            return {k: export(v) for k, v in x.items()}
        if isinstance(x, tuple):
            return [export(v) for v in x]
        return x

    return export(value)
