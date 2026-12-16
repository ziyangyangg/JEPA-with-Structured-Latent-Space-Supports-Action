"""V9 G0 / GC0 / G1 / GC1 action-conditioned physical predictor. One shared F, four supervision experiments.

Inputs: StepRoot compiled once by model.predictor (the archived M1 API),
and a dense prefix of native commands. No target, binding, language, future
sensor, arm ID or phase reaches the physical transition. A robot *interface*
selects the native command adapter. The old M1 RootStep is never run here.

B observed roots, L candidates per root, H intervals, N=B*L independent rows.
J=19 bodies in environment[0:16], palm/TCP[16], fingers[17:19] order.
World SI units, active body-to-world rotations, angular rates in rad/s.
Edges are directed i -> j. H0 is a boundary, interval k ends at H(k+1).

The optional event readout has no path into subsequent states. Its loss can
differentiate through the predicted geometry and recurrent hidden states.
The G1 / GC1 derivative loss differentiates this exact rollout, with no extra
head. GC1 shares F between tasks. Only the Code loss trains the event head.
See predictor_linear.TangentMap and predictor_supervision.Sensitivity.
No trainable shortcut around Z and no fallback to M1.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import Enum

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import decoder as d
from . import latent_physics as physics
from .latent_formation import DynamicState, RootConditions, StructuredLatent
from .predictor import PORTS, StepRoot


class Run(str, Enum):
    """Predictor supervision factorial. Independent of Encoder geometry_mode."""

    G0 = "G0"  # physical state and rigid trajectory
    GC0 = "GC0"  # + interval DynamicsCode
    G1 = "G1"  # + signed hand direction loss
    GC1 = "GC1"  # + both, with no feedback between the two paths

    @property
    def code(self) -> bool:
        """Return whether this run owns the auxiliary interval head."""
        return self in (Run.GC0, Run.GC1)

    @property
    def jacobian(self) -> bool:
        """Return whether signed physical J supervision is required for the run."""
        return self in (Run.G1, Run.GC1)


@dataclass(frozen=True)
class PredictorConfig:
    """One common architecture. Change only run in a paired four-way comparison."""

    run: Run = Run.G0
    width: int = 192
    heads: int = 6
    layers: int = 3
    ffn: int = 384
    action_width: int = 64
    code_seed: int = 7101  # separate RNG stream for both Code groups
    geometry_bias: bool = True  # only disable in a separate architecture study

    topology_bias: bool = True  # False for interfaces lacking a structural estimate

    def __post_init__(self) -> None:
        """Accept exact run names and reject impossible head layouts before allocation."""
        object.__setattr__(self, "run", Run(self.run))
        dims = (self.width, self.heads, self.layers, self.ffn, self.action_width)
        if any(type(n) is not int or n < 1 for n in dims) or self.width % self.heads:
            raise ValueError("Positive dimensions and an integral head width required")


@dataclass(frozen=True)
class CommandBatch:
    """One homogeneous query bucket at 20 Hz. Known zero is a real command.

    Trim/bucket on the data side. For ragged inputs use one batch per actual
    requested prefix length, retain the original root/parent reduction keys.
    Never fill an unknown command with zero or feed future eligibility into F.
    """

    u: Tensor  # FP32 [B,L,H,A], A=7 OSC6 + jaw or 4 XYZ + full opening in m
    dt_s: Tensor  # FP32 [B,L,H], seconds for each interval
    known: Tensor  # bool [B,L,H], supplied control, independent of label masks

    execution_order: tuple[
        str, ...
    ] = ()  # [N] externally assigned branch IDs, never fed to F

    @classmethod
    def from_ns(
        cls, u: Tensor, elapsed_ns: Tensor, branches: tuple[str, ...] = ()
    ) -> CommandBatch:
        """Turn integral [B,L,H] interval lengths into canonical FP32 seconds."""
        if (
            elapsed_ns.shape != u.shape[:-1]
            or elapsed_ns.dtype != torch.int64
            or (elapsed_ns != 50_000_000).any()
        ):
            raise ValueError("Expected exactly 50,000,000 ns per issued interval")
        return cls(
            u,
            u.new_full(elapsed_ns.shape, 0.05),
            torch.ones_like(u[..., 0], dtype=torch.bool),
            branches,
        )

    def validate(self, root: StepRoot) -> tuple[int, int, int]:
        """Check shapes, units and data outside the transformed kernel. Return B,L,H."""
        port = root.latent.interface
        if self.u.ndim != 4 or port not in PORTS:
            raise ValueError("Expected a known native interface and [B,L,H,A]")
        b, l, h, a = self.u.shape
        if (
            b != len(root.snapshot.keys)
            or l < 1
            or not 1 <= h <= 8
            or a != (7 if port == "D293_OSC" else 4)
        ):
            raise ValueError(
                "Wrong batch, candidate count, horizon or native command width"
            )
        if any(
            t.device != root.latent.values.device
            for t in (self.u, self.known, self.dt_s)
        ):
            raise ValueError("Root and commands must share a device")
        if (
            self.known.shape != (b, l, h)
            or self.known.dtype != torch.bool
            or not self.known.all()
        ):
            raise ValueError("Trim to complete known command prefixes before rollout")
        if self.u.dtype != torch.float32 or not torch.isfinite(self.u).all():
            raise ValueError("Finite FP32 commands required")
        if (
            self.dt_s.shape != (b, l, h)
            or self.dt_s.dtype != torch.float32
            or not torch.isclose(
                self.dt_s, self.dt_s.new_tensor(0.05), rtol=0.0, atol=1e-8
            ).all()
        ):
            raise ValueError("V9 review clock is exactly 50 ms")
        if port == "D293_OSC" and not (self.u[..., 6].abs() == 1).all():
            raise ValueError("D293 jaw must be -1 or +1")
        if self.execution_order and (
            len(self.execution_order) != b * l
            or any(
                len(set(self.execution_order[i : i + l])) != l
                for i in range(0, b * l, l)
            )
        ):
            raise ValueError("Expected distinct execution IDs per root")
        return b, l, h


@dataclass(frozen=True)
class WorldState:
    """X at one boundary. All recurrent memory lives here, including 2,270 free values."""

    physical: DynamicState  # [N,19,...] and [N,38], see latent_formation.DynamicState
    visual: Tensor  # [N,8,96] future visual memory, no raw-pixel supervision
    body: Tensor  # [N,19,78] free dynamic body content, not local COM
    control: Tensor  # [N,20] controller memory beyond values and validity
    rotation_ok: Tensor  # bool [N,19], model-side computability only

    @classmethod
    def lift(cls, root: StepRoot) -> WorldState:
        """Take H0 dynamic fields from a compiled root. Preserve its free rows and graph."""
        z = root.latent
        free = torch.cat((z.entities.values, z.parts.values), 1)[..., 18:]
        return cls(root.state, z.visual, free, z.controller[:, 76:], root.rotation_ok)

    def values(self, fixed: RootConditions) -> Tensor:
        """Pack X and fixed C_r as canonical FP32 [N,32,96] without root FK.

        Mirrors decoder._canonical with no data-dependent Python tests inside
        the numerical path. Checked against that implementation by contract tests.
        """
        s = self.physical
        # 3 origin + 6 consecutive columns + 3 v_origin + 3 omega + 3 local COM.
        body = torch.cat(
            (
                s.origin_ref,
                physics.columns(s.rotation_ref_from_body),
                s.velocity_ref,
                s.omega_ref,
                fixed.com_offset_local,
                self.body,
            ),
            -1,
        )
        ctrl = torch.cat(
            (
                s.controller.masked_fill(~s.controller_valid, 0),
                s.controller_valid.to(s.controller),
                self.control,
            ),
            -1,
        )
        return torch.cat(
            (self.visual, body[:, :16], ctrl[:, None], body[:, 16:], fixed.context), 1
        )


@dataclass(frozen=True)
class RigidReadout:
    """Physical quantities from one and the same pose. No learned trajectory head."""

    com: Tensor  # [N,19,3] world m
    com_velocity: Tensor  # [N,19,3] world m/s
    points: Tensor  # [N,19,6,3] world m, constant body-local identities

    @classmethod
    def from_state(cls, x: WorldState, fixed: RootConditions) -> RigidReadout:
        """Transport fixed offsets as column vectors. Validity for training is separate."""
        s = x.physical
        r = s.rotation_ref_from_body
        arm = (r @ fixed.com_offset_local[..., None]).squeeze(-1)
        return cls(
            s.origin_ref + arm,
            s.velocity_ref + torch.linalg.cross(s.omega_ref, arm),
            s.origin_ref[:, :, None] + fixed.anchors_local @ r.transpose(-1, -2),
        )


@dataclass(frozen=True)
class IntervalCode:
    """Unnormalized event logits for one interval. Inapplicable source tails are None."""

    edges: Tensor | None = None  # L3 [N,19,19,3], active/loaded/sliding
    dual: Tensor | None = None  # L3 [N,16], simultaneous same-body dual load
    global_events: Tensor | None = (
        None  # D293 [N,6], see predictor_supervision.D293_EVENTS
    )


@dataclass(frozen=True)
class Rollout:
    """H+1 numerical states and optional H interval records. No observed future."""

    root: StepRoot  # root selected once, [N,...], fixed identity shared
    query: CommandBatch  # Original native controls and clock, also used by sparse JVP.
    states: tuple[WorldState, ...]  # index h, including H0
    events: tuple[IntervalCode, ...]  # empty if no Code requested

    def latent(self, h: int) -> Tensor:
        """Return [B,L,32,96] in the original Z order at boundary h, including H0."""
        if type(h) is not int or not 0 <= h < len(self.states):
            raise ValueError("Boundary outside the computed trajectory")
        return (
            self.states[h]
            .values(self.root.snapshot.fixed)
            .unflatten(0, self.query.u.shape[:2])
        )

    def trajectory(self) -> Tensor:
        """Stack world material points [B,L,H+1,19,6,3] including the model's own H0."""
        c = self.root.snapshot.fixed
        points = torch.stack(
            [RigidReadout.from_state(x, c).points for x in self.states], 1
        )
        return points.unflatten(0, self.query.u.shape[:2])

    def check_keys(self, h: int, keys: tuple[d.SampleKey, ...]) -> None:
        """Check one supplied receipt per future row without materializing future Z.

        The data adapter checks actual execution. This method checks lineage,
        ordered views and SHA-256 of the little-endian FP32 prefix [0,h).
        Unexecuted proposals keep numerical outputs only. Hashes are outside AD.
        """
        if (
            type(h) is not int
            or not 1 <= h < len(self.states)
            or len(keys) != len(self.root.snapshot.keys)
        ):
            raise ValueError("One execution key per candidate at a positive boundary")
        u = (
            self.query.u.flatten(0, 1)[:, :h]
            .detach()
            .cpu()
            .contiguous()
            .numpy()
            .astype("<f4", copy=False)
        )
        if (
            self.query.execution_order
            and tuple(k.branch for k in keys) != self.query.execution_order
        ):
            raise ValueError("Execution order differs from the command manifest")
        for key, obs, row in zip(keys, self.root.snapshot.keys, u, strict=True):
            if (
                key.lineage != obs.lineage
                or key.view_ids != obs.view_ids
                or key.horizon != h
                or key.command_digest != hashlib.sha256(row.tobytes()).hexdigest()
            ):
                raise ValueError(
                    "Execution lineage, view order or command prefix mismatch"
                )

    def executed_frame(self, h: int, keys: tuple[d.SampleKey, ...]) -> d.ForecastFrame:
        """Pack one verified boundary as [N,32,96] for Decoder.decode_forecast."""
        self.check_keys(h, keys)
        snap = self.root.snapshot
        x = self.states[h]
        z = StructuredLatent(
            self.latent(h).flatten(0, 1),
            snap.fixed.reference_frame,
            snap.fixed.interface,
        )
        return d.ForecastFrame(z, x.physical, snap.fixed, h, snap, keys, x.rotation_ok)


class TokenProjection(nn.Module):
    """Project public rows to 28 dynamic queries and four read-only context rows."""

    def __init__(self, cfg: PredictorConfig):
        """Allocate role-shared projections. The 16 environment slots share ONE role."""
        super().__init__()
        d_model = cfg.width
        self.visual = nn.Linear(96, d_model)
        self.body = nn.Linear(
            147, d_model
        )  # 96 row + 32 condition + 18 anchors + 1 existence
        self.control = nn.Linear(134, d_model)  # 96 row incl. valid + 38 supported
        self.context = nn.Linear(96, d_model)
        self.role = nn.Embedding(
            17, d_model
        )  # 8 visual + 1 env + 3 hand + 1 ctrl + 4 context

        # Checkpointed calibration, never estimated from the current candidate batch.
        # [3,3] workspace origins in metres. Set the OSC centre from fit roots.
        self.register_buffer("center_m", torch.zeros(len(PORTS), 3))
        self.register_buffer(
            "roles",
            torch.tensor([*range(8), *([8] * 16), 9, 10, 11, 12, 13, 14, 15, 16]),
        )
        # q, dq, latch, effort and last command, in each interface's native units.
        scales = []
        for port in PORTS:
            arm = 0 if port == "L3_P" else 7
            q = [1.0] * arm + [0.05] * (9 - arm)
            dq = [1.0] * arm + [0.1] * (9 - arm)
            last = [1.0] * 7 if port == "D293_OSC" else [0.01] * 4 + [1.0] * 3
            scales.append(q + dq + [0.1] * 4 + [5.0] * 9 + last)
        self.register_buffer("controller_scale", torch.tensor(scales))

    def forward(self, x: WorldState, c: RootConditions) -> tuple[Tensor, Tensor]:
        """X,C_r -> D [N,28,d] in visual/body/control order, M [N,4,d].

        Normalize continuous inputs using fit-only frozen scales. Do not
        standardize rotation columns or masks. Keep public SI tensors intact.
        """
        s = x.physical
        i = PORTS.index(c.interface)
        # [N,19,96] in the compiler's body order. Free channels remain recurrent.
        raw = torch.cat(
            (
                (s.origin_ref - self.center_m[i]) / 0.1,
                physics.columns(s.rotation_ref_from_body),
                s.velocity_ref / 0.1,
                s.omega_ref,
                c.com_offset_local / 0.05,
                x.body,
            ),
            -1,
        )
        body = self.body(
            torch.cat(
                (
                    raw,
                    c.object_condition,
                    c.anchors_local.flatten(-2) / 0.05,
                    c.existence_logits[..., None],
                ),
                -1,
            )
        )
        # Clear unknown values BEFORE scaling. Never replace a missing sensor by a
        # valid zero. The final 38 channels specify capability, not measurement.
        ctrl = (
            s.controller.masked_fill(~s.controller_valid, 0) / self.controller_scale[i]
        )
        control = self.control(
            torch.cat(
                (
                    ctrl,
                    s.controller_valid.to(ctrl),
                    x.control,
                    s.controller_supported.to(ctrl),
                ),
                -1,
            )
        )
        roles = self.role(
            self.roles
        )  # [32,d], identical role for all environment slots
        dynamic = torch.cat((self.visual(x.visual), body, control[:, None]), 1)
        return dynamic + roles[:28], self.context(c.context) + roles[28:]


class NativeAction(nn.Module):
    """Encode one native command. Never read a suffix, teacher or schedule."""

    def __init__(self, cfg: PredictorConfig):
        """Allocate separate OSC/P/R1 maps, discrete jaw, clock and interface embeddings."""
        super().__init__()
        a = cfg.action_width
        self.adapters = nn.ModuleDict(
            {p: nn.Linear(6 if p == "D293_OSC" else 4, a) for p in PORTS}
        )
        self.jaw = nn.Embedding(2, a)
        self.interface = nn.Embedding(3, a)
        self.clock = nn.Linear(1, a)
        self.mix = nn.Sequential(nn.SiLU(), nn.Linear(a, a))
        # Only continuous commands use these buffers. Neutral defaults are one
        # OSC unit or 1 cm for L3, including its full finger opening change.
        self.register_buffer("mean", torch.zeros(len(PORTS), 6))
        self.register_buffer("scale", torch.tensor([[1.0] * 6, [0.01] * 6, [0.01] * 6]))

    @torch.no_grad()
    def calibrate(self, port: str, controls: Tensor) -> None:
        """Fit once on issued training controls [M,7/4]. Leave constant axes well scaled."""
        osc = port == "D293_OSC"
        i = PORTS.index(port)
        if (
            controls.ndim != 2
            or not len(controls)
            or controls.shape[1] != (7 if osc else 4)
            or not controls.isfinite().all()
        ):
            raise ValueError("Finite training commands of one native port required")
        continuous = controls[:, : 6 if osc else 4].to(self.mean)
        std, mean = torch.std_mean(continuous, dim=0, unbiased=False)
        self.mean[i, : len(mean)].copy_(mean)
        self.scale[i, : len(mean)].copy_(std.clamp_min(0.1 if osc else 0.001))

    def forward(self, u: Tensor, dt_s: Tensor, port: str) -> Tensor:
        """Native [N,7/4], seconds [N] -> a [N,64]. Preserve continuous gradients.

        OSC6 is native with +1 closing the binary jaw. L3 XYZ and full opening
        are metres, positive means wider. Use dt/0.05 and a fit-only scale.
        """
        i = PORTS.index(port)
        width = 6 if port == "D293_OSC" else 4
        continuous = (u[:, :width] - self.mean[i, :width]) / self.scale[i, :width]
        a = (
            self.adapters[port](continuous)
            + self.interface.weight[i]
            + self.clock(dt_s[:, None] / 0.05)
        )
        if port == "D293_OSC":
            a = a + self.jaw(
                (u[:, 6] > 0).long()
            )  # no straight-through binary derivative
        return self.mix(a)


class RelativeGeometry(nn.Module):
    """Share one bias across the blocks. Code may also read post-step geometry."""

    def __init__(self, cfg: PredictorConfig):
        """Map 18 physical channels plus one root topology prior to one bias per head."""
        super().__init__()
        self.use_topology = cfg.topology_bias
        self.register_buffer("self_edge", torch.eye(19, dtype=torch.bool))
        self.bias = nn.Sequential(
            nn.Linear(19, 32), nn.SiLU(), nn.Linear(32, cfg.heads)
        )

    def forward(self, x: WorldState, c: RootConditions) -> Tensor:
        """Return [N,19,19,18] for row i and key j, from estimates only.

        [R_i^T d / .1m, R_i^T(vj-vi-omega_i cross d)/.1(m/s),
        vec(R_i^T R_j), ok_position, ok_rotation, ok_velocity]. d and v
        use world COM coordinates. Clear unknowns before arithmetic.
        """
        s = x.physical
        r = s.rotation_ref_from_body
        # A degenerate orientation cannot support a co-rotating frame. Zero
        # operands before matmul, so unknown values cannot poison neighbouring edges.
        rot_ok = x.rotation_ok & torch.isfinite(r).all((-2, -1))
        pos_ok = (
            rot_ok
            & torch.isfinite(s.origin_ref).all(-1)
            & torch.isfinite(c.com_offset_local).all(-1)
        )
        vel_ok = (
            pos_ok
            & torch.isfinite(s.velocity_ref).all(-1)
            & torch.isfinite(s.omega_ref).all(-1)
        )
        r = r.masked_fill(~rot_ok[..., None, None], 0)
        arm = (
            r @ c.com_offset_local.masked_fill(~pos_ok[..., None], 0)[..., None]
        ).squeeze(-1)
        p = s.origin_ref.masked_fill(~pos_ok[..., None], 0) + arm
        w = s.omega_ref.masked_fill(~vel_ok[..., None], 0)
        v = s.velocity_ref.masked_fill(~vel_ok[..., None], 0) + torch.linalg.cross(
            w, arm
        )
        # [N,i,j,3] COM differences. Row-vector storage makes d @ R_i
        # equivalent to R_i^T d. Subtract the frame transport term before rotating.
        delta = p[:, None] - p[:, :, None]
        rel_v = v[:, None] - v[:, :, None] - torch.linalg.cross(w[:, :, None], delta)
        relative_R = r.transpose(-1, -2)[:, :, None] @ r[:, None]
        valid = torch.stack((pos_ok, rot_ok, vel_ok), -1)
        mask = valid[:, :, None] & valid[:, None]
        return torch.cat(
            (
                ((delta @ r) / 0.1).masked_fill(~mask[..., 0:1], 0),
                ((rel_v @ r) / 0.1).masked_fill(~mask[..., 2:3], 0),
                relative_R.flatten(-2).masked_fill(~mask[..., 1:2], 0),
                mask.to(r),
            ),
            -1,
        )

    def attention_bias(self, edge: Tensor, c: RootConditions) -> Tensor:
        """[N,19,19,18] -> [N,heads,28,32]. Zero diagonal and non-body pairs.

        Body indices occupy 8:27 on both axes. Never suppress self attention.
        The last four keys are read-only context. Topology is not contact.
        """
        t = (
            c.topology_logits
            if self.use_topology
            else torch.zeros_like(c.topology_logits)
        )
        body = self.bias(torch.cat((edge, t[..., None]), -1)).permute(0, 3, 1, 2)
        # [N,heads,19,19] -> [N,heads,28,32]. Q tail = controller,
        # K tail = controller plus four immutable context rows.
        return F.pad(body.masked_fill(self.self_edge, 0), (8, 5, 8, 1))


class ActionBlock(nn.Module):
    """One pre-norm, action-modulated Transformer layer, shared across time only."""

    def __init__(self, cfg: PredictorConfig):
        """Allocate a 28-query / 32-key attention block with zero dropout."""
        super().__init__()
        width = cfg.width
        self.heads = cfg.heads
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(cfg.action_width, 6 * width)
        )
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.ffn = nn.Sequential(
            nn.Linear(width, cfg.ffn), nn.SiLU(), nn.Linear(cfg.ffn, width)
        )

    def forward(
        self, dynamic: Tensor, memory: Tensor, action: Tensor, bias: Tensor | None
    ) -> Tensor:
        """D [N,28,d], M [N,4,d], a [N,64], optional bias [N,6,28,32] -> D'.

        Six modulations: shift, scale and residual gate for attention and FFN.
        Both gates start around one. M contributes K,V only. Math attention
        must support second mixed derivatives, with no candidate-axis mixing.
        """
        return self.apply_modulation(
            dynamic, memory, self.modulation(action)[:, None], bias
        )

    def apply_modulation(
        self, dynamic: Tensor, memory: Tensor, affine: Tensor, bias: Tensor | None
    ) -> Tensor:
        """Apply [N,1,6*d] native action modulation to all 28 dynamic rows.

        The offline path audit may supply [N,28,6*d] to hold a subset of
        rows at nominal modulation. Training and inference always broadcast
        one native control per branch. No new weights or slot identity inputs.
        """
        bq, sq, gq, bf, sf, gf = affine.chunk(6, -1)
        t = (1 + sq) * self.norm(dynamic) + bq
        source = torch.cat((t, self.norm(memory)), 1)  # [N,32,d] read-only K/V input
        key, value = self.key_value(source).chunk(2, -1)
        q, k, v = (
            z.unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for z in (self.query(t), key, value)
        )
        # Explicit math attention keeps JVP and reverse-over-forward available
        # on CPU/Mac. Only keys are normalized, never sibling candidates.
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        weights = (logits if bias is None else logits + bias).softmax(-1)
        attended = (weights @ v).transpose(1, 2).flatten(-2)
        d = dynamic + (1 + gq) * self.out(attended)
        return d + (1 + gf) * self.ffn((1 + sf) * self.norm(d) + bf)


class StateUpdate(nn.Module):
    """F0 writeback. Future hand motion has a single direct estimate per DOF."""

    def __init__(self, cfg: PredictorConfig):
        """Allocate parallel physical/free outputs. No second trajectory decoder."""
        super().__init__()
        self.body = nn.Linear(cfg.width, 90)  # 3+3+3+3+78
        self.visual = nn.Linear(cfg.width, 96)
        self.control = nn.Linear(cfg.width, 20)

    def forward(
        self, x: WorldState, hidden: Tensor, u: Tensor, c: RootConditions
    ) -> WorldState:
        """X_k, normalized [N,28,d], native [N,A], C_r -> X_(k+1).

        Add 0.01*d_o m, left multiply Exp(0.1*d_theta rad), add 0.10*d_v
        m/s and 1*d_omega rad/s. Advance all free memories. Preserve support,
        clear future observed and unsupervised feedback, update last command
        and only verified latches. Do not recompile FK from predicted Z.
        """
        s = x.physical
        do, dr, dv, dw, free = self.body(hidden[:, 8:27]).split((3, 3, 3, 3, 78), -1)
        # Spatial perturbations left-multiply body -> world R. No velocity
        # integration constraint at impacts. Reuse the zero-angle stable series.
        rot = physics.so3_exp(0.1 * dr) @ s.rotation_ref_from_body
        osc = c.interface == "D293_OSC"
        old = s.controller.masked_fill(~s.controller_valid, 0)
        # q, dq, effort have no measured future. L3 commands change the
        # latched target (not measured joint position) by the issued increment.
        if osc:
            latch = torch.zeros_like(old[:, 18:22])
            latch_ok = torch.zeros_like(s.controller_valid[:, 18:22])
            last = torch.cat((u[:, :6], u[:, 6:].detach()), 1)
        else:
            latch = old[:, 18:22] + u
            latch_ok = s.controller_valid[:, 18:22]
            last = F.pad(u, (0, 3))
        valid = torch.cat(
            (
                torch.zeros_like(s.controller_valid[:, :18]),
                latch_ok,
                torch.zeros_like(s.controller_valid[:, 22:31]),
                s.controller_supported[:, 31:],
            ),
            1,
        )
        valid = valid & s.controller_supported
        ctrl = torch.cat(
            (
                torch.zeros_like(old[:, :18]),
                latch,
                torch.zeros_like(old[:, 22:31]),
                last,
            ),
            1,
        )
        future = DynamicState(
            s.origin_ref + 0.01 * do,
            rot,
            s.velocity_ref + 0.1 * dv,
            s.omega_ref + dw,
            ctrl.masked_fill(~valid, 0),
            valid,
            torch.zeros_like(valid),
            s.controller_supported,
        )
        return WorldState(
            future,
            x.visual + self.visual(hidden[:, :8]),
            x.body + free,
            x.control + self.control(hidden[:, 27]),
            x.rotation_ok,
        )


class DynamicsCode(nn.Module):
    """Optional interval classifier. Only reads predictions and never writes to X."""

    def __init__(self, cfg: PredictorConfig):
        """Allocate a shared edge embedding and independent L3 / D293 tails."""
        super().__init__()
        self.edge = nn.Linear(2 * cfg.width + cfg.action_width + 36, 96)
        self.l3 = nn.Linear(96, 3)
        self.dual = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 1))
        self.osc = nn.Sequential(
            nn.Linear(384 + cfg.width + cfg.action_width, 96),
            nn.SiLU(),
            nn.Linear(96, 6),
        )

    def forward(
        self, hidden: Tensor, action: Tensor, before: Tensor, after: Tensor, port: str
    ) -> IntervalCode:
        """[N,28,d], [N,64] and two [N,19,19,18] edges -> source logits.

        Sum the five column-block projections of [hi,hj,a,e0,e1] plus ONE
        bias before SiLU. Pool palm/left/right-to-scene and off-diagonal
        scene edges for OSC. Use same-object left/right edges for L3 dual.
        """
        n, slots, width = hidden.shape
        action_width = self.edge.in_features - 2 * width - 36
        if (
            port not in PORTS
            or slots != 28
            or action.shape != (n, action_width)
            or before.shape != (n, 19, 19, 18)
            or after.shape != before.shape
        ):
            raise ValueError(
                "Expected a native port and aligned hidden, action and edge rows"
            )
        # h [N,19,d] excludes eight visual slots and the final controller slot.
        # e0/e1 are dimensionless directed features of two predicted boundaries.
        # Preserve the dense affine map without expanding [N,19,19,484].
        h = hidden[:, 8:27]
        wi, wj, wa, w0, w1 = self.edge.weight.split(
            (width, width, action_width, 18, 18), dim=1
        )
        m = F.silu(
            F.linear(h, wi)[:, :, None]
            + F.linear(h, wj)[:, None, :]
            + F.linear(action, wa, self.edge.bias)[:, None, None]
            + F.linear(before, w0)
            + F.linear(after, w1)
        )  # [N,19,19,96], ordered body pairs. Do not detach either endpoint.
        if port == "D293_OSC":
            # No source identities enter the readout. Pool all 16 scene slots,
            # not just the slots later assigned to a real teacher object.
            hand = m[:, 16:, :16].mean(2).flatten(1)  # [N,288], palm, L, R
            env = m[:, :16, :16]
            scene = (env.sum((1, 2)) - env.diagonal(dim1=1, dim2=2).sum(-1)) / 240
            context = torch.cat((hand, scene, hidden[:, 27], action), -1)
            return IntervalCode(global_events=self.osc(context))  # [N,6]
        directed = self.l3(m)  # [N,19,19,3], active, loaded, sliding
        edges = (directed + directed.transpose(1, 2)) * 0.5
        # For each target j, combine BOTH finger -> j edges, preserving chirality.
        # Dual is a separate simultaneous-load event, not a product of marginals.
        fingers = torch.cat((m[:, 17, :16], m[:, 18, :16]), -1)
        return IntervalCode(edges=edges, dual=self.dual(fingers).squeeze(-1))


class Predictor(nn.Module):
    """Single V9 entry. Owns F and an optional read-only head, never the upstream stack.

    Use StepRoot.compile(z, compiler, keys) OR StepRoot.from_scene(z, scene)
    once before calling. Each call handles one dense native command bucket.
    """

    def __init__(self, cfg: PredictorConfig | None = None):
        """Allocate identical physical layers in all runs before optional Code.

        Each physical layer uses a seeded small-gain initialization. Fit-only
        scales are checkpoint buffers and never depend on inference batches.
        """
        super().__init__()
        cfg = cfg or PredictorConfig()
        self.cfg = cfg
        self.tokens = TokenProjection(cfg)
        self.action = NativeAction(cfg)
        self.geometry = RelativeGeometry(cfg)
        self.blocks = nn.ModuleList(ActionBlock(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width, eps=1e-6, elementwise_affine=False)
        self.write = StateUpdate(cfg)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                gain = 1.0
                if layer in (self.write.body, self.write.visual, self.write.control):
                    gain = 0.05
                elif layer is self.geometry.bias[-1] or any(
                    layer is b.modulation[-1] for b in self.blocks
                ):
                    gain = 0.1
                nn.init.normal_(layer.weight, std=gain / math.sqrt(layer.in_features))
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Embedding):
                nn.init.normal_(layer.weight, std=0.02)
        self.code = None
        if cfg.run.code:
            # Construct on CPU before .to(device). Do not perturb the common RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg.code_seed)
                self.code = DynamicsCode(cfg)

    def step(
        self,
        x: WorldState,
        c: RootConditions,
        u: Tensor,
        dt_s: Tensor,
        *,
        emit_code: bool = False,
    ) -> tuple[WorldState, IntervalCode | None]:
        """Advance [N] rows by one command [N,A] and clock [N], never by a chunk.

        X' is computed before Code sees either boundary. No event, teacher,
        forecast key, time index or future observation can enter F.
        """
        if emit_code and self.code is None:
            raise ValueError("This run has no DynamicsCode head")
        dynamic, memory = self.tokens(x, c)
        action = self.action(u, dt_s, c.interface)
        edge = self.geometry(x, c) if self.cfg.geometry_bias or emit_code else None
        bias = self.geometry.attention_bias(edge, c) if self.cfg.geometry_bias else None
        for block in self.blocks:
            dynamic = block(dynamic, memory, action, bias)
        hidden = self.norm(dynamic)
        future = self.write(x, hidden, u, c)
        event = None
        if emit_code:
            event = self.code(
                hidden, action, edge, self.geometry(future, c), c.interface
            )
        return future, event

    def rollout_tensors(
        self,
        x0: WorldState,
        c: RootConditions,
        u: Tensor,
        dt_s: Tensor,
        *,
        emit_code: bool = False,
    ) -> tuple[tuple[WorldState, ...], tuple[IntervalCode, ...]]:
        """Unroll [N,H,A] with [N,H] clocks, returning H+1 states and 0 or H codes.

        Keep this numerical path free of hashes, label checks, branch IDs,
        compilation and stop-gradient. For torch.func return a tensor readout
        of these states from the closure, not a Python Rollout object.
        """
        states = [x0]
        events = []
        for k in range(u.shape[1]):
            x, event = self.step(
                states[-1], c, u[:, k], dt_s[:, k], emit_code=emit_code
            )
            states.append(x)
            if emit_code:
                if event is None:
                    raise RuntimeError("Missing interval output")
                events.append(event)
        return tuple(states), tuple(events)

    def forward(
        self, root: StepRoot, query: CommandBatch, *, emit_code: bool = False
    ) -> Rollout:
        """[B] observed roots + [B,L,H,A] -> one shared rollout per candidate.

        Use indices [0,...,0,1,...,1,...] once. The label adapter must apply
        exactly this ordering to its own root binding. Numerical proposals
        require no claim that they were actually executed.
        """
        b, l, h = query.validate(root)
        # Never retain externally mutable storage. clone preserves the continuous
        # control graph for JVP, BPTT and sparse nominal recomputation.
        query = CommandBatch(
            query.u.clone(),
            torch.full_like(query.dt_s, 0.05),
            query.known.clone(),
            tuple(query.execution_order),
        )
        if root.snapshot.fixed.object_condition.shape != (b, 19, 32):
            raise ValueError("V9 requires 32 root condition values per body")
        selected = root.select([i for i in range(b) for _ in range(l)])
        x = WorldState.lift(selected)
        states, events = self.rollout_tensors(
            x,
            selected.snapshot.fixed,
            query.u.flatten(0, 1),
            query.dt_s.flatten(0, 1),
            emit_code=emit_code,
        )
        if len(states) != h + 1 or len(events) != (h if emit_code else 0):
            raise RuntimeError("Wrong boundary or event count")
        return Rollout(selected, query, states, events)
