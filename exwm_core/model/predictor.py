"""M1 Root-Step. Observed Z -> one immutable root -> independent H1 candidates.

Only a native issued command and a positive interval in seconds enter the
transition. Branch names, parents and command hashes are provenance, never
features. The fitted ports below use world axes, no base-frame approximation.
B counts candidate rows after selection, J=19 is 16 unordered scene slots plus
palm/TCP and two fingers. All public state is FP32, with left SO(3) updates.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import decoder as d
from . import latent_physics as physics
from .latent_formation import DynamicState, PhysicsCompiler, StructuredLatent

PORTS = ("D293_OSC", "L3_P", "L3_R1")


@dataclass(frozen=True)
class StepRoot:
    """Compiled H0, bound once. Selection copies rows without calling FK again."""

    latent: StructuredLatent
    state: DynamicState
    snapshot: d.RootSnapshot
    rotation_ok: Tensor  # [B,J] raw six-column validity before canonicalization

    def __post_init__(self):
        z = self.latent
        keys = self.snapshot.keys
        if (
            z.reference_frame != "world"
            or z.interface not in PORTS
            or self.snapshot.fixed.interface != z.interface
            or self.snapshot.fixed.reference_frame != z.reference_frame
            or not keys
            or len(keys) != len(z.values)
            or any(
                k.horizon or k.interface != z.interface or k.reference_frame != "world"
                for k in keys
            )
        ):
            raise ValueError("Inconsistent observed root identity")
        if (
            self.rotation_ok.shape != (len(keys), 19)
            or self.rotation_ok.dtype != torch.bool
        ):
            raise ValueError("Expected rotation validity [B,19]")

    @classmethod
    def compile(
        cls,
        z: StructuredLatent,
        compiler: PhysicsCompiler,
        keys: tuple[d.SampleKey, ...],
    ):
        """No appearance decoder required. Use from_scene when Decoder already ran."""
        z = replace(z, values=d._ordinary(z.values))
        c = compiler(z)
        frame = d.DecoderFrame(z, c.initial, c.fixed, 0)
        return cls._pack(
            frame,
            d.RootSnapshot(c.fixed, keys),
            d.GeometryReadout(d.DecoderConfig())(frame).rotation_valid,
        )

    @classmethod
    def from_scene(cls, z: StructuredLatent, scene: d.SceneOutput):
        if (
            scene.horizon
            or scene.keys != scene.snapshot.keys
            or scene.geometry.fixed is not scene.snapshot.fixed
        ):
            raise ValueError("Expected one keyed observed scene")
        g = scene.geometry
        return cls._pack(
            d.DecoderFrame(z, g.state, g.fixed, 0), scene.snapshot, g.rotation_valid
        )

    @classmethod
    def _pack(cls, frame, snapshot, ok):
        s = frame.state
        s = replace(s, controller=s.controller.masked_fill(~s.controller_valid, 0))
        return cls(replace(frame.latent, values=d._canonical(frame)), s, snapshot, ok)

    def select(self, indices: list[int]):
        snap = self.snapshot.select(indices)
        return StepRoot(
            replace(self.latent, values=self.latent.values[indices]),
            d._take(self.state, indices),
            snap,
            self.rotation_ok[indices],
        )

    def canonical(self) -> Tensor:
        """Rebuild from X and C, ignoring stale explicit copies in Z."""
        return d._canonical(
            d.DecoderFrame(self.latent, self.state, self.snapshot.fixed, 0)
        )


def command_keys(root: StepRoot, u: Tensor, branches: tuple[str, ...]):
    """Hash the actual FP32 H1 command, never the logged suffix or an action ID."""
    if len(branches) != len(root.snapshot.keys) or len(u) != len(branches):
        raise ValueError("Candidate identity length mismatch")
    raw = u.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    return tuple(
        replace(
            k,
            horizon=1,
            branch=b,
            command_digest=hashlib.sha256(x.tobytes()).hexdigest(),
        )
        for k, b, x in zip(root.snapshot.keys, branches, raw, strict=True)
    )


def control_scales(interface):
    """Output increments and Huber units. Linear q in m, revolute q in rad,
    dq per second, measured effort in N or Nm. Unsupported columns are masked.
    Latch and previous command have exact updates and no supervised residual.
    """
    arm = 0 if interface == "L3_P" else 7
    return torch.tensor(
        [0.05] * arm
        + [0.005] * (9 - arm)
        + [1.0] * arm
        + [0.1] * (9 - arm)
        + [0.01] * 4
        + [5.0] * 9
        + [1.0] * 7
    )


def command_features(interface: str, u: Tensor, dt: Tensor) -> Tensor:
    """[B,7/4] -> [B,7/5]. OSC6 native, no assumed metric conversion.
    L3 XYZ and full opening increment in m. Time is actual seconds / 50 ms.
    The binary OSC jaw is embedded separately, +1 closes. L3 positive opens.
    """
    osc = interface == "D293_OSC"
    if (
        interface not in PORTS
        or u.ndim != 2
        or u.shape[1] != (7 if osc else 4)
        or dt.shape != (len(u),)
        or u.dtype != torch.float32
        or dt.dtype != u.dtype
        or not u.isfinite().all()
        or not dt.isfinite().all()
        or (dt <= 0).any()
    ):
        raise ValueError("One finite native action and positive FP32 dt per root")
    if osc and not (u[:, 6].abs() == 1).all():
        raise ValueError("Discrete OSC jaw must be +/-1")
    return torch.cat((u[:, :6] if osc else u / 0.01, dt[:, None] / 0.05), 1)


def _controller(s, u, delta, interface):
    # [B,38] = q9 | dq9 | latch4 | effort9 | last issued7.
    # Missing feedback remains unavailable. No command -> measured effort shortcut.
    c = s.controller.masked_fill(~s.controller_valid, 0)
    x = c + F.pad(delta[:, :18], (0, 20)) + F.pad(delta[:, 18:], (22, 7))
    last = F.pad(u, (0, 7 - u.shape[1]))
    if interface == "D293_OSC":
        last = torch.cat((last[:, :6], last[:, 6:].detach()), 1)
    latch = c[:, 18:22] if interface == "D293_OSC" else c[:, 18:22] + u
    x = torch.cat((x[:, :18], latch, x[:, 22:31], last), 1)
    valid = torch.cat((s.controller_valid[:, :31], s.controller_supported[:, 31:]), 1)
    return x.masked_fill(~valid, 0), valid


def _frame(root, state, latent, u, branches):
    fixed = root.snapshot.fixed
    z = replace(latent, values=d._canonical(d.DecoderFrame(latent, state, fixed, 1)))
    return d.ForecastFrame(
        z,
        state,
        fixed,
        1,
        root.snapshot,
        command_keys(root, u, branches),
        root.rotation_ok,
    )


class RootStep(nn.Module):
    """One dense, permutation-equivariant shared body update; no candidate mixing.

    F0 predicts displacement directly. F1 changes only the position integrator.
    A small tied residual updates the 2,270 free scalars. The same residual
    features feed physical readouts so there is no disconnected future head.
    H1 physics alone does not certify future appearance fidelity.
    """

    def __init__(
        self,
        interface: str,
        width: int = 48,
        mode: str = "F0",
        condition_width: int = 32,
        *,
        predict_feedback: bool | None = None,
    ):
        super().__init__()
        if interface not in PORTS or mode not in ("F0", "F1") or width < 4:
            raise ValueError("Invalid step configuration")
        self.interface, self.mode = interface, mode
        # Original fit labels provide D293 q only. L3 controller estimates
        # are opt-in for diagnostics until actual feedback training is allowed.
        self.predict_feedback = (
            (interface == "D293_OSC") if predict_feedback is None else predict_feedback
        )
        self.register_buffer("scale", control_scales(interface))
        self.register_buffer("role", torch.tensor([0] * 16 + [1, 2, 3]))
        self.action = nn.Linear(7 if interface == "D293_OSC" else 5, width)
        self.jaw = nn.Embedding(2, width) if interface == "D293_OSC" else None
        self.kind = nn.Embedding(4, width)
        self.control = nn.Linear(96, width)
        self.context = nn.Linear(96, width)
        self.visual = nn.Linear(96, width)
        self.body = nn.Linear(96 + condition_width + 3, width)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Sequential(
            nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.body_free = nn.Linear(width, 78)
        self.ctrl_free = nn.Linear(width, 20)
        self.motion = nn.Linear(width + 78, 12)
        self.feedback = nn.Linear(width + 20, 27)

    def advance(self, root: StepRoot, u: Tensor, dt: Tensor):
        """Differentiable kernel, including continuous commands. No keys or teachers."""
        if root.latent.interface != self.interface or len(u) != len(root.latent.values):
            raise ValueError("Wrong control port or batch")
        a = self.action(command_features(self.interface, u, dt))
        if self.jaw is not None:
            a = a + self.jaw((u[:, 6] > 0).long())
        z, s, c = root.canonical(), root.state, root.snapshot.fixed
        # [B,19,96] ordered robot roles only. Explicit geometry relative to TCP
        # improves conditioning without imposing a learned contact cut-off.
        body = torch.cat((z[:, 8:24], z[:, 25:28]), 1)
        rel = (s.origin_ref - s.origin_ref[:, 16:17]) / 0.1
        h = self.body(torch.cat((body, c.object_condition, rel), -1)) + self.kind(
            self.role
        )
        control = self.control(torch.asinh(z[:, 24]))
        ctx = self.context(c.context.mean(1))
        # Tied appearance projection, one different update per visual row.
        v = z[:, :8]
        visual_h = F.silu(self.visual(v) + (control + ctx + a)[:, None])
        v = v + 0.05 * F.linear(visual_h, self.visual.weight.T)
        global_token = a + ctx + control + self.visual(v).mean(1)
        q, k, value = self.qkv(self.norm(h)).chunk(3, -1)
        logits = q @ k.transpose(-1, -2) / math.sqrt(h.shape[-1])
        weights = (logits + F.logsigmoid(c.existence_logits[:, None, :])).softmax(-1)
        h = self.mix(
            torch.cat((h, weights @ value, global_token[:, None].expand_as(h)), -1)
        )
        bf = self.body_free(h)
        do, dr, dv, dw = self.motion(torch.cat((h, bf), -1)).chunk(4, -1)
        tau = dt[:, None, None] / 0.05
        vel = s.velocity_ref + 0.2 * tau * dv
        pos = s.origin_ref + (
            0.01 * tau * do
            if self.mode == "F0"
            else 0.5 * dt[:, None, None] * (s.velocity_ref + vel)
        )
        rot = physics.so3_exp(0.1 * tau * dr) @ s.rotation_ref_from_body
        # Aggregate robot and environment tokens separately from the batch axis.
        g = h[:, 16:].mean(1) + global_token
        cf = self.ctrl_free(g)
        delta = (
            self.feedback(torch.cat((g, cf), 1))
            * torch.cat((self.scale[:18], self.scale[22:31]))
            * tau[:, 0]
        )
        ctrl, valid = _controller(s, u, delta, self.interface)
        if not self.predict_feedback:
            valid = valid.clone()
            valid[:, :18] = False
            valid[:, 22:31] = False
            ctrl = ctrl.masked_fill(~valid, 0)
        state = replace(
            s,
            origin_ref=pos,
            rotation_ref_from_body=rot,
            velocity_ref=vel,
            omega_ref=s.omega_ref + tau * dw,
            controller=ctrl,
            controller_valid=valid,
            controller_observed=torch.zeros_like(valid),
        )
        body = body + F.pad(0.05 * bf, (18, 0))
        ctrl_row = z[:, 24] + F.pad(0.05 * cf, (76, 0))
        free = torch.cat(
            (v, body[:, :16], ctrl_row[:, None], body[:, 16:], c.context), 1
        )
        return state, replace(root.latent, values=free)

    def forward(
        self, root: StepRoot, u: Tensor, dt: Tensor, branches: tuple[str, ...]
    ) -> d.ForecastFrame:
        """Return a keyed H1 for Decoder.decode_forecast. Never recompile the future."""
        state, latent = self.advance(root, u, dt)
        return _frame(root, state, latent, u, branches)


def baseline(
    root: StepRoot, u: Tensor, dt: Tensor, branches: tuple[str, ...], mode: str
):
    """Copy or constant velocity in world axes. Carry exact known controller rules."""
    if mode not in ("copy", "cv"):
        raise ValueError("Unknown baseline")
    command_features(root.latent.interface, u, dt)
    s = root.state
    step = dt[:, None, None] if mode == "cv" else torch.zeros_like(dt[:, None, None])
    ctrl, valid = _controller(s, u, u.new_zeros(len(u), 27), root.latent.interface)
    state = replace(
        s,
        origin_ref=s.origin_ref + step * s.velocity_ref,
        rotation_ref_from_body=physics.so3_exp(step * s.omega_ref)
        @ s.rotation_ref_from_body,
        controller=ctrl,
        controller_valid=valid,
        controller_observed=torch.zeros_like(valid),
    )
    return _frame(root, state, root.latent, u, branches)
