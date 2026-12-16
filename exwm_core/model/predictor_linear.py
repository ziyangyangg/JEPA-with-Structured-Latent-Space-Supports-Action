"""Matrix-free local derivatives of the *same* V9 transition used for prediction.

One query selects one continuous input block and one tensor-valued readout.
No stored dense matrix, teacher, event logit, extra weight or gradient shortcut.
The caller must keep parameters unchanged between rollout and the products.
Use a fresh query for each model version, operating point and contact mode.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .decoder import SampleKey
from .latent_formation import PhysicsCompiler, RootConditions, StructuredLatent
from .latent_physics import so3_exp
from .predictor import StepRoot
from .predictor_supervision import Sensitivity
from .predictor_v9 import CommandBatch, Predictor, Rollout, WorldState

# N=B*L for a branch-local query, N=B for a single command plan per raw root.
Readout = Callable[[WorldState, RootConditions], Tensor]


@dataclass(frozen=True)
class TangentMap:
    """A differentiable vector map with a fixed tangent support.

    point and valid have identical shapes. A false entry is a discrete,
    absent or unsupported coordinate. JVP refuses that excitation. VJP
    returns zero there, never a claim of a measured physical zero.
    """

    point: Tensor
    valid: Tensor
    fn: Callable[[Tensor], Tensor]

    def jvp(self, v: Tensor) -> Tensor:
        """Apply Jv. Input matches point in native units. Output matches fn(point)."""
        if (
            v.shape != self.point.shape
            or v.dtype != self.point.dtype
            or v.device != self.point.device
            or not v.isfinite().all()
            or (v[~self.valid] != 0).any()
        ):
            raise ValueError(
                "Expected a finite continuous tangent on valid coordinates"
            )
        return Sensitivity.jvp(self.fn, self.point, v)

    def vjp(self, w: Tensor) -> Tensor:
        """Apply J^T w on the same support. No Jacobian is materialized."""
        if (
            w.dtype != self.point.dtype
            or w.device != self.point.device
            or not w.isfinite().all()
        ):
            raise ValueError("Expected finite adjoint in readout units")
        return Sensitivity.vjp(self.fn, self.point, w).masked_fill(~self.valid, 0)

    @classmethod
    def local(
        cls,
        net: Predictor,
        pred: Rollout,
        field: str,
        *,
        start: int = 0,
        end: int | None = None,
        read: Readout = WorldState.values,
    ) -> TangentMap:
        """Differentiate a suffix [start,end) at the recorded predicted X_start.

        U [N,H',6 or 4] excludes OSC jaw. X.origin_ref / velocity_ref /
        omega_ref [N,19,3] are world m, m/s, rad/s. X.rotation is a *left*
        perturbation [N,19,3] in world radians, centered at zero. X.controller
        [N,38] uses only known continuous fields. X.visual/body/control
        are [N,8,96], [N,19,78], [N,20] free features. Hold C fixed for X.
        C.* holds X_start fixed, even for quantities that share a Z0 ancestor.
        Its six float fields have the shapes in RootConditions. This API
        does not identify a coefficient of friction or an external mass.
        Default output [N,32,96] is the public latent at H_end. A callback
        can return physical positions, material points or any continuous X block.
        """
        stop = len(pred.states) - 1 if end is None else end
        if not 0 <= start < stop < len(pred.states):
            raise ValueError("Expected nonempty causal rollout interval")
        x, c = pred.states[start], pred.root.snapshot.fixed
        u = pred.query.u.flatten(0, 1)[:, start:stop]
        dt = pred.query.dt_s.flatten(0, 1)[:, start:stop]
        s = x.physical

        def output(state=x, fixed=c, issued=u):
            """All paths advance the actual model without recomputing the prefix."""
            chain, _ = net.rollout_tensors(state, fixed, issued, dt)
            return read(chain[-1], fixed)

        def dense(point, fn):
            return cls(point, torch.ones_like(point, dtype=torch.bool), fn)

        if field == "U":
            width = 6 if c.interface == "D293_OSC" else 4
            return dense(
                u[..., :width],
                lambda a: output(issued=torch.cat((a, u[..., width:]), -1)),
            )
        domain, _, name = field.partition(".")
        if domain == "C" and name in (
            "context",
            "object_condition",
            "anchors_local",
            "com_offset_local",
            "existence_logits",
            "topology_logits",
        ):
            return dense(
                getattr(c, name), lambda p: output(fixed=replace(c, **{name: p}))
            )
        if domain != "X":
            raise ValueError("Unknown continuous query")
        if name in ("visual", "body", "control"):
            return dense(
                getattr(x, name), lambda p: output(state=replace(x, **{name: p}))
            )

        def physical(key, p):
            return output(state=replace(x, physical=replace(s, **{key: p})))

        if name in ("origin_ref", "velocity_ref", "omega_ref"):
            return dense(getattr(s, name), lambda p: physical(name, p))
        if name == "rotation":
            zero = torch.zeros_like(s.origin_ref)
            return cls(
                zero,
                x.rotation_ok[..., None].expand_as(zero),
                lambda delta: physical(
                    "rotation_ref_from_body", so3_exp(delta) @ s.rotation_ref_from_body
                ),
            )
        if name == "controller":
            valid = _controller_support(x, c)
            return cls(
                s.controller,
                valid,
                lambda p: physical(name, torch.where(valid, p, s.controller)),
            )
        raise ValueError("Unknown or discrete state block")

    @classmethod
    def total_z0(
        cls,
        net: Predictor,
        z: StructuredLatent,
        compiler: PhysicsCompiler,
        keys: tuple[SampleKey, ...],
        q: CommandBatch,
        *,
        read: Readout = WorldState.values,
    ) -> TangentMap:
        """Total derivative through P(Z0) *and* Q(Z0), before any H0 override.

        [B,32,96] raw latent -> [B,L,...] at the last boundary. The raw
        six-column representation is orthonormalized inside the map. For a
        physical rotation tangent use local('X.rotation'). Fixed identities,
        binary jaw and availability bits are outside the tangent space.
        This factory deliberately takes the raw encoder output, never an
        already calibrated/teacher-replaced StepRoot. Supply a differentiable
        calibration explicitly if studying a different initialization law.
        """
        root = StepRoot.compile(z, compiler, keys)
        b, l, _ = q.validate(root)
        if not root.rotation_ok.all():
            raise ValueError("Degenerate source rotation in total Z0 derivative")
        valid = torch.ones_like(z.values, dtype=torch.bool)
        valid[:, 24, :38] = _controller_support(
            WorldState.lift(root), root.snapshot.fixed
        )
        valid[:, 24, 38:76] = False
        index = torch.arange(b, device=z.values.device).repeat_interleave(l)
        u = q.u.flatten(0, 1)
        clock = torch.full_like(q.dt_s.flatten(0, 1), 0.05)

        def output(raw):
            # Both paths are inside the transform. The compiler reconstructs
            # FK, SO(3), anchors and interaction conditions from this same z.
            src = replace(z, values=torch.where(valid, raw, z.values))
            expanded = replace(src, values=src.values.index_select(0, index))
            env = compiler(expanded)
            s = env.initial
            s = replace(s, controller=s.controller.masked_fill(~s.controller_valid, 0))
            bodies = torch.cat((expanded.entities.values, expanded.parts.values), 1)
            x = WorldState(
                s,
                expanded.visual,
                bodies[..., 18:],
                expanded.controller[:, 76:],
                root.rotation_ok.index_select(0, index),
            )
            states, _ = net.rollout_tensors(x, env.fixed, u, clock)
            return read(states[-1], env.fixed).unflatten(0, (b, l))

        return cls(z.values, valid, output)


def _controller_support(x: WorldState, c: RootConditions) -> Tensor:
    """[N,38] available supported scalars. OSC last-command index 37 is binary."""
    s = x.physical
    ok = s.controller_valid & s.controller_supported
    if c.interface == "D293_OSC":
        ok[:, 37] = False
    return ok
