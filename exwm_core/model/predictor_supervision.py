"""Training-side contracts for V9. This module is never imported by physical F.

Teacher flow: signed source -> validate clock and receipts -> H0-only binding
-> boundary, interval and sparse direction targets -> per-atom numerators
-> global parent reductions -> one factorial objective. Missing != negative.
F sees only StepRoot and CommandBatch. No optional teacher is needed for G0.

B roots, L siblings, N=B*L, H control intervals, K=H+1 boundaries, J=19
bodies, P=6 local points. Dense labels are in the model's H0-bound slot
order. Every Label stores values and an independent boolean validity mask.
Do not infer validity from predicted existence, finite padding or visibility.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from typing import Protocol

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .decoder import Label, RootBinding, SampleKey
from .latent_formation import RootConditions
from .predictor import PORTS, StepRoot
from .predictor_v9 import (
    CommandBatch,
    Predictor,
    RigidReadout,
    Rollout,
    Run,
    WorldState,
)

# Resolve by schema names (EXWM_Mix_20261214/mix.py), never slice an unknown version.
D293_EVENTS = (
    "one_finger",
    "bilateral",
    "strict_slip",
    "release",
    "physical_empty_v1",
    "plate_contact",
)
L3_EVENTS = ("active", "loaded", "sliding")


class TrajectoryFamily(IntEnum):
    """One source-selected displacement readout per body, fixed at H0."""

    MATERIAL_POINT = 0
    ORIGIN = 1
    CENTER_OF_MASS = 2
    UNAVAILABLE = 3


class HandProtocol(str, Enum):
    """Readout units are metres. The 15D protocol adds two 50 mm palm levers."""

    ORIGIN9 = "origin9"
    POINT9 = "point9"
    ORIGIN15 = "origin15_50mm"
    POINT15 = "point15_50mm"

    @property
    def width(self) -> int:
        """Dimension of both the readout and its signed coordinate mask."""
        return 15 if self in (self.ORIGIN15, self.POINT15) else 9

    @property
    def uses_points(self) -> bool:
        """True only for an explicit pair of material anchors per direction."""
        return self in (self.POINT9, self.POINT15)


@dataclass(frozen=True)
class BoundaryTargets:
    """Dense H0..H teachers. Per-coordinate masks match vectors, R uses [B,L,K,J].

    Choose origin OR COM per field via a frozen source map. In particular
    v_com = v_origin + omega cross (R c). Never count both as independent.
    A zero-coverage Label has a false mask, not a supervised zero.
    """

    position: Label  # [B,L,K,J,3], world m
    rotation: Label  # [B,L,K,J,3,3], body -> world, fixed representative R*S
    velocity: Label  # [B,L,K,J,3], world m/s
    omega: Label  # [B,L,K,J,3], spatial rad/s
    position_is_com: Tensor  # bool [B,J], fixed across siblings and time
    velocity_is_com: Tensor  # bool [B,J], independent provenance
    points: Label  # [B,L,K,J,P,3], world m, signed material points only
    relative: Label  # [B,L,K,16,3], object in predicted/true palm frame, m
    finger_gap: Label  # [B,L,K,1], m between the same two signed points
    trajectory_family: Tensor  # int64 [B,J], TrajectoryFamily enum, H0 only
    finger_points: Tensor  # int64 [B,2], left/right anchor IDs, -1 means unsupported


@dataclass(frozen=True)
class EventTargets:
    """One source schema per microbatch. Unknown observability is not absence.

    A known positive substep proves interval presence. A negative needs full
    coverage. For dual load, combine fingers at identical substep AND object,
    then take any over time. Undirected edges contribute once after averaging
    opposite logits. Table edges without a slot and all self edges are invalid.
    """

    schema: str
    edges: Label | None = None  # L3 [B,L,H,19,19,3] in L3_EVENTS order
    dual: Label | None = None  # L3 [B,L,H,16], same-object simultaneous load
    global_events: Label | None = None  # D293 [B,L,H,6] in D293_EVENTS order

    # Independent reader provenance. receipts[k][b*L+l] identifies the executed
    # prefix ending at H(k+1), never an episode-wide or next-tick outcome.
    # Direct numerical unit tests may construct unkeyed stand-ins. The mixed
    # training API always requires exact receipts when consuming Code labels.
    receipts: tuple[tuple[SampleKey, ...], ...] | None = None

    def validate(self, port: str, shape: tuple[int, ...]) -> None:
        """Check the V9 canonical event dictionary and its active tail before P3."""
        if port not in PORTS or len(shape) != 3:
            raise ValueError("Invalid port or interval shape for Code schema")
        source = "D293_V1" if port == "D293_OSC" else "L3_V2"
        if self.schema != source:
            raise ValueError("Unknown or incompatible event schema")
        tails = (
            (None, None, (6,)) if source == "D293_V1" else ((19, 19, 3), (16,), None)
        )
        for field, tail in zip(
            (self.edges, self.dual, self.global_events), tails, strict=True
        ):
            if (field is None) != (tail is None) or (
                field is not None
                and (
                    field.valid.dtype != torch.bool
                    or field.values.device != field.valid.device
                    or field.values.dtype != torch.float32
                    or field.values.shape != (*shape, *tail)
                    or field.valid.shape != field.values.shape
                    or not torch.isin(
                        field.values[field.valid].float(),
                        field.values.new_tensor([0.0, 1.0], dtype=torch.float32),
                    ).all()
                )
            ):
                raise ValueError("Missing, invalid or inapplicable event tail")
        if self.edges is not None:
            v, m = self.edges.values, self.edges.valid
            if (
                m.diagonal(dim1=3, dim2=4).any()
                or not torch.equal(m, m.transpose(3, 4))
                or ((v != v.transpose(3, 4)) & m).any()
            ):
                raise ValueError("Expected symmetric L3 evidence without self edges")


@dataclass(frozen=True)
class HandDirections:
    """One signed hand protocol per set of D eligible nominal work points.

    The adapter verifies the five execution histories, identical suffix,
    controller snapshot, clipping, mode, dose agreement and repeat noise.
    Side order is nominal, -a, +a, -2a, +2a. U0a..U4 alone are insufficient.
    Training uses a full difference in metres, not a derivative divided twice.
    """

    protocol: HandProtocol  # selects calibrated finger pair or separately signed finger origins
    receipts: tuple[tuple[SampleKey, ...], ...]  # D x 5, tied to signed row and horizon
    nominal: Tensor  # int64 [D], row of flattened [B,L] nominal branch
    horizon: Tensor  # int64 [D], 1 or 2. First protocol perturbs source step zero.
    direction: Tensor  # FP32 [D,A_cont] native tangent. 6 OSC or 4 L3, never binary
    dose: Tensor  # FP32 [D], positive a in the protocol's direction units
    delta_m: Label  # [D,9 or 15] full physical difference Y(+a)-Y(-a) and coord mask
    finger_points: (
        Tensor | None
    )  # int64 [D,2] root-specific indices, or origin protocol

    def __post_init__(self) -> None:
        """Reject unknown versions and anchor IDs incompatible with the readout."""
        proto = HandProtocol(self.protocol)
        object.__setattr__(self, "protocol", proto)
        ids = self.finger_points
        if proto.uses_points != (ids is not None) or (
            ids is not None
            and (
                ids.shape != (self.nominal.numel(), 2)
                or ids.dtype != torch.long
                or ids.device != self.nominal.device
                or (ids < 0).any()
                or (ids >= 6).any()
            )
        ):
            raise ValueError(
                "Readout protocol and per-direction finger point IDs disagree"
            )

    def to(self, device: torch.device | str) -> HandDirections:
        """Move all D rows with validity, nominal offsets and optional point IDs.

        Receipts are immutable host metadata. Keep all values in source FP32
        and integer indices in int64, independent of mixed-precision training.
        """
        return replace(
            self,
            nominal=self.nominal.to(device),
            horizon=self.horizon.to(device),
            direction=self.direction.to(device),
            dose=self.dose.to(device),
            delta_m=Label(
                self.delta_m.values.to(device), self.delta_m.valid.to(device)
            ),
            finger_points=None
            if self.finger_points is None
            else self.finger_points.to(device),
        )

    def prefix(self, h: int) -> HandDirections | None:
        """Restrict to issued commands [0,h), without relabeling any H2 row as H1.

        Branch counts and order are unchanged. A prefix with no signed
        directions has no J term, and must not trigger a J optimizer step.
        """
        if (
            type(h) is not int
            or h < 1
            or h > 8
            or len(self.receipts) != len(self.nominal)
        ):
            raise ValueError("Expected signed directions and H1..8 prefix")
        idx = (self.horizon <= h).nonzero().flatten()
        if not len(idx):
            return None
        return replace(
            self,
            receipts=tuple(self.receipts[i] for i in idx.tolist()),
            nominal=self.nominal[idx],
            horizon=self.horizon[idx],
            direction=self.direction[idx],
            dose=self.dose[idx],
            delta_m=Label(self.delta_m.values[idx], self.delta_m.valid[idx]),
            finger_points=None
            if self.finger_points is None
            else self.finger_points[idx],
        )

    def check_receipts(
        self, targets: PredictorTargets, query: CommandBatch | None = None
    ) -> None:
        """Check sparse teacher identity and coverage outside AD before scheduling J.

        The source adapter still has to verify actual side doses, smoothness,
        common snapshots and permissions. Five distinct digests cannot prove them.
        """
        size = self.nominal.numel()
        delta = self.delta_m
        if not size or len(self.receipts) != size:
            raise ValueError("One set of five receipts per signed direction required")
        if (
            self.nominal.shape != (size,)
            or self.nominal.dtype != torch.long
            or self.horizon.shape != (size,)
            or self.horizon.dtype != torch.long
            or self.dose.shape != (size,)
            or self.dose.dtype != torch.float32
            or not self.dose.isfinite().all()
            or (self.dose <= 0).any()
            or self.direction.ndim != 2
            or self.direction.shape[0] != size
            or self.direction.dtype != torch.float32
            or not self.direction.isfinite().all()
            or (self.direction == 0).all(-1).any()
            or delta.values.shape != (size, self.protocol.width)
            or delta.valid.shape != (size, self.protocol.width)
            or delta.valid.dtype != torch.bool
            or not delta.valid.any(-1).all()
            or not delta.values[delta.valid].isfinite().all()
        ):
            raise ValueError(
                "Expected positive dose, direction and valid hand coordinates"
            )
        prefixes = targets.physical_prefix.flatten(0, 1)
        for i, h, sides in zip(
            self.nominal.tolist(), self.horizon.tolist(), self.receipts, strict=True
        ):
            if (
                not 1 <= h <= min(2, len(targets.keys))
                or not 0 <= i < len(prefixes)
                or not prefixes[i, h - 1]
            ):
                raise ValueError("Missing nominal physical prefix")
            nominal = targets.keys[h - 1][i]
            if (
                len(sides) != 5
                or sides[0] != nominal
                or len({k.command_digest for k in sides}) != 5
                or any(
                    k.lineage != nominal.lineage
                    or k.horizon != h
                    or k.view_ids != nominal.view_ids
                    for k in sides
                )
            ):
                raise ValueError(
                    "Expected the same nominal and four distinct side receipts"
                )
        if (
            any(
                t.device != targets.physical_prefix.device
                for t in (
                    self.direction,
                    self.nominal,
                    self.horizon,
                    self.dose,
                    delta.values,
                    delta.valid,
                )
            )
            or delta.values.dtype != torch.float32
        ):
            raise ValueError(
                "Direction tensors must share the physical device and FP32 SI convention"
            )
        used = set()
        for row, (i, h, sides) in enumerate(
            zip(
                self.nominal.tolist(), self.horizon.tolist(), self.receipts, strict=True
            )
        ):
            # Five signed records must also occur among the common physical
            # examples. Cross-root substitution and replaying an axis twice
            # cannot be detected by a nonempty digest check alone.
            l = targets.physical_prefix.shape[1]
            start = (i // l) * l
            keys = targets.keys[h - 1][start : start + l]
            if len({k.branch for k in sides}) != 5 or any(k not in keys for k in sides):
                raise ValueError("Direction receipts outside the common physical group")
            idx = [start + keys.index(k) for k in sides]
            # A simultaneous reversal of sign, v and the two witness pairs
            # is the same physical experiment, not a second observation.
            identity = (h, idx[0], tuple(sorted(idx[1:])))
            if not prefixes[idx, h - 1].all() or identity in used:
                raise ValueError("Duplicate or censored direction receipts")
            used.add(identity)
            if sides[0].source_version.startswith("TJ3/"):
                # This source signs only the first three ORIGIN9 coordinates
                # in the hand adapter, at one native translation dose.
                v = self.direction[row]
                if (
                    self.protocol is not HandProtocol.ORIGIN9
                    or delta.valid[row, 3:].any()
                    or self.dose[row] != 0.02
                    or v.shape != (6,)
                    or v[3:].ne(0).any()
                    or v.eq(1).sum() != 1
                    or v.ne(0).sum() != 1
                ):
                    raise ValueError("TJ3 requires an approved TCP-only unit direction")
            if query is None:
                continue
            # Verify the *actual* FP32 command rows. Raw source checks use
            # FP64 before projection. Unchanged bytes include the binary jaw
            # and signed zero on every non-source axis and later control tick.
            u = query.u.flatten(0, 1)[idx, :h].detach().contiguous()
            width = 6 if u.shape[-1] == 7 else 4
            if self.direction.shape[1] != width:
                raise ValueError("Mismatched native direction width")
            change = self.direction[row].detach() * self.dose[row].detach()
            touched = torch.zeros_like(u[0], dtype=torch.bool)
            touched[0, :width] = change != 0
            fixed = u[:, ~touched].contiguous().view(torch.int32)
            amp = u.new_tensor([-1, 1, -2, 2])[:, None]
            actual = u[1:, 0, :width] - u[:1, 0, :width]
            # Bound subtraction error by FP32 ulps *at the issued command*,
            # never by a fixed tolerance that could hide a tiny wrong dose.
            tol = (
                4
                * torch.finfo(u.dtype).eps
                * (u[1:, 0, :width].abs() + u[:1, 0, :width].abs() + change.abs())
            )
            if (
                not torch.equal(fixed, fixed[:1].expand_as(fixed))
                or ((actual - amp * change).abs() > tol).any()
                or ((actual * amp * change <= 0) & (change != 0)).any()
            ):
                raise ValueError(
                    "Direction receipts disagree with dose, sign, jaw or suffix"
                )
            if targets.boundary is not None:
                # At least the palm block can be independently tied to the
                # shared physical rows for every protocol. 2e-7 m accounts
                # for rounding two world positions of order one metre.
                pos = targets.boundary.position
                side = pos.values.flatten(0, 1)[idx, h, 16]
                valid = pos.valid.flatten(0, 1)[idx, h, 16].all(0)
                mask = delta.valid[row, :3]
                if (mask & ~valid).any() or not torch.allclose(
                    (side[2] - side[1])[mask],
                    delta.values[row, :3][mask],
                    atol=2e-7,
                    rtol=1e-5,
                ):
                    raise ValueError(
                        "Palm full difference is not aligned with physical witnesses"
                    )


@dataclass(frozen=True)
class PredictorTargets:
    """Target-side only. Identical physical support across the four runs."""

    keys: tuple[tuple[SampleKey, ...], ...]  # H x N, executed prefix hashes at h=1..H
    binding: RootBinding  # B H0 teacher -> model maps, never an input to F
    physical_prefix: Tensor  # bool [B,L,H], signed contiguous physics prefixes
    boundary: BoundaryTargets
    events: EventTargets | None = None
    directions: HandDirections | None = None  # sparse, not required on every microbatch


@dataclass(frozen=True)
class CodeRecord:
    """Serializable probability on [interval, interval+1), in 50 ms ticks.

    Edges use ascending H0 slot IDs. Dual has a compound actor (both fingers).
    D293 has global scope and cannot localize an event to a particular slot.
    These are model candidates, without any access to teacher visibility.
    """

    schema_version: str
    interval: int
    actor_slot: int | tuple[int, int] | None
    target_slot: int | None
    predicate: str
    probability: float
    scope: str


def code_records(pred: Rollout, root: int, branch: int) -> Iterator[CodeRecord]:
    """Decode one branch into source-typed records. No future labels or H0 matcher."""
    b, l, h = pred.query.known.shape
    if not (0 <= root < b and 0 <= branch < l and len(pred.events) == h):
        raise ValueError("Request a computed Code branch")
    row = root * l + branch
    for k, event in enumerate(pred.events):
        if pred.root.latent.interface == "D293_OSC":
            values = event.global_events[row].detach().float().sigmoid().tolist()
            for name, p in zip(D293_EVENTS, values, strict=True):
                yield CodeRecord("D293_V1", k, None, None, name, p, "interval")
        else:
            edges = event.edges[row].detach().float().sigmoid().tolist()
            for i in range(19):
                for j in range(i + 1, 19):
                    for name, p in zip(L3_EVENTS, edges[i][j], strict=True):
                        yield CodeRecord("L3_V2", k, i, j, name, p, "unordered_pair")
            for j, p in enumerate(event.dual[row].detach().float().sigmoid().tolist()):
                yield CodeRecord("L3_V2", k, (17, 18), j, "dual", p, "same_object")


def event_fields(
    pred: Rollout, y: PredictorTargets
) -> Iterator[tuple[str, Tensor, Tensor, Tensor]]:
    """Yield predicate, logits, detached target, valid, each tensor [B,L,H,E].

    E=171 unordered pairs, 16 possible dual targets or one global event.
    The physical prefix excludes terminated/corrupt executions. A missing
    boundary coordinate does not censor an independently observed event.
    Use this same selection for metrics, readout probes and the actual loss.
    """
    prefix = y.physical_prefix
    b, l, h = prefix.shape
    target = y.events
    if (
        target is None
        or len(pred.events) != h
        or pred.query.known.shape != prefix.shape
    ):
        raise ValueError(
            "Code requires signed interval labels and matching predictions"
        )
    if any(k.source_version.startswith("TJ3/") for k in pred.root.snapshot.keys):
        raise ValueError("TJ3 Code is audit-only and has no signed training schema")
    if target.receipts is not None and target.receipts != y.keys:
        raise ValueError("Code receipts disagree with interval or physical branch")
    if target.receipts is None and any(
        k.source_version.startswith("D293_fit/") for k in pred.root.snapshot.keys
    ):
        raise ValueError("Missing D293 interval receipts")
    target.validate(pred.root.latent.interface, (b, l, h))
    for tail in ("edges", "dual", "global_events"):
        lab = getattr(target, tail)
        rows = [getattr(e, tail) for e in pred.events]
        if lab is None:
            if any(x is not None for x in rows):
                raise ValueError("Inapplicable Code prediction tail")
            continue
        expected = (b * l, *lab.values.shape[3:])
        if (
            any(
                x is None
                or x.shape != expected
                or x.device != prefix.device
                or not x.is_floating_point()
                for x in rows
            )
            or lab.values.device != prefix.device
        ):
            raise ValueError("Incorrect Code prediction shape, device or dtype")
        logits = torch.stack(rows, 1).unflatten(0, (b, l)).float()
        truth, valid = lab.values.detach().float(), lab.valid
        if tail == "edges":
            # DynamicsCode symmetrizes logits before any sigmoid. Gather once.
            i, j = torch.triu_indices(19, 19, 1, device=prefix.device)
            for c, name in enumerate(L3_EVENTS):
                yield (
                    name,
                    logits[..., i, j, c],
                    truth[..., i, j, c],
                    valid[..., i, j, c] & prefix[..., None],
                )
        elif tail == "dual":
            yield "dual", logits, truth, valid & prefix[..., None]
        else:
            for c, name in enumerate(D293_EVENTS):
                s = slice(c, c + 1)
                yield (
                    name,
                    logits[..., s],
                    truth[..., s],
                    valid[..., s] & prefix[..., None],
                )


class TeacherAdapter(Protocol):
    """Source-specific data seam. Separate raw observed evidence from future teachers."""

    def bind_root(self, root: StepRoot, h0: object) -> RootBinding:
        """Match [B,J_raw] H0 teachers once, with role, local point and symmetry mapping.

        Store unmatched as -1 and clear their masks before any gather. Apply S^T
        to local anchors when a teacher rotation is represented as R*S.
        """
        ...

    def assemble(
        self, binding: RootBinding, query: CommandBatch, records: object, run: Run
    ) -> PredictorTargets:
        """Align receipts, source masks and [B,L,H,A] commands to fixed H0 slots.

        L3 raw 0..2 go to 16..18. Validate both edge axes. D293 has 17 named
        points and 13 visibility entries, never a reshape into 19*6 points.
        Keep recorded, root-committed and paired eligibility separate. Check
        ancestor, world, snapshot, clock and rollout permissions before use.
        """
        ...


class Sensitivity:
    """Parameter-free operators on one differentiable tensor-to-tensor map.

    For X keep C_r fixed and perturb valid state tangents. For total Z0
    recompile P(Z0) and Q(Z0) inside the closure. For C_r hold X0 fixed.
    An internal condition derivative is not a physical friction derivative.
    """

    @staticmethod
    def jvp(fn: Callable[[Tensor], Tensor], point: Tensor, v: Tensor) -> Tensor:
        """Return Dfn(point)v in output shape, e.g. [D,2,9], preserving mixed AD."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError("inference_mode disables the forward AD needed for JVP")
        return torch.func.jvp(fn, (point,), (v,))[1]

    @staticmethod
    def vjp(fn: Callable[[Tensor], Tensor], point: Tensor, adjoint: Tensor) -> Tensor:
        """Return Dfn(point)^T adjoint in input shape, without forming a dense matrix."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError("inference_mode disables the backward AD needed for VJP")
        _, pullback = torch.func.vjp(fn, point)
        return pullback(adjoint)[0]

    @staticmethod
    def hand_m(
        x: WorldState,
        c: RootConditions,
        points: Tensor | None = None,
        *,
        protocol: HandProtocol = HandProtocol.ORIGIN9,
    ) -> Tensor:
        """Read [N,9 or 15] metres. Never select an anchor from a future contact.

        Order: world palm origin, optional 50 mm world-oriented palm X and Y
        vectors, then palm-local left and right finger coordinates. Two non-
        collinear levers detect rotations that cancel in the local coordinates.
        """
        proto = HandProtocol(protocol)
        s = x.physical
        palm = s.origin_ref[:, 16]
        r = s.rotation_ref_from_body[:, 16]
        if proto.uses_points != (points is not None):
            raise ValueError("Finger convention does not match hand protocol")
        if points is None:
            tips = s.origin_ref[:, 17:19]
        else:
            if points.shape != (len(palm), 2) or points.dtype != torch.long:
                raise ValueError("Expected int64 [N,2] calibrated finger anchors")
            anchors = RigidReadout.from_state(x, c).points[:, 17:19]
            tips = anchors.gather(
                2, points[:, :, None, None].expand(-1, -1, 1, 3)
            ).squeeze(2)
        local = (tips - palm[:, None]) @ r
        lever = (
            0.05 * r[:, :, :2].transpose(1, 2).flatten(1)
            if proto.width == 15
            else palm[:, :0]
        )
        return torch.cat((palm, lever, local.flatten(1)), 1)

    @classmethod
    def hand_jvp(
        cls, model: Predictor, pred: Rollout, labels: HandDirections
    ) -> Tensor:
        """Recompute sparse nominal paths. [D,A_cont] directions -> [D,9/15] tangents.

        Only the selected nominal root/controls enter rollout_tensors. No
        external finite difference is supplied to the network. Extra side
        trajectories remain common ordinary physics examples in all runs.
        """
        idx = labels.nominal
        h = labels.horizon
        n = pred.query.u.shape[0] * pred.query.u.shape[1]
        width = 6 if pred.query.u.shape[-1] == 7 else 4
        if (
            idx.dtype != torch.long
            or idx.ndim != 1
            or not len(idx)
            or (idx < 0).any()
            or (idx >= n).any()
            or h.dtype != torch.long
            or h.shape != idx.shape
            or (h < 1).any()
            or (h > min(2, pred.query.u.shape[2])).any()
            or labels.direction.shape != (len(idx), width)
            or not labels.direction.isfinite().all()
        ):
            raise ValueError("Expected eligible nominal H1/H2 source-zero directions")
        roots = pred.root.select(idx.tolist())
        x0 = WorldState.lift(roots)
        c = roots.snapshot.fixed
        # Keep D293's discrete jaw fixed. L3 opening is continuous.
        end = int(h.max())
        u = pred.query.u.flatten(0, 1)[idx, :end]
        clock = pred.query.dt_s.flatten(0, 1)[idx, :end]
        nominal = u[..., :width]
        v = torch.cat(
            (labels.direction.detach()[:, None], torch.zeros_like(nominal[:, 1:])), 1
        )

        def readout(continuous: Tensor) -> Tensor:
            """[D,H<=2,A_cont] -> [D,9/15] selected hand responses, never event logits."""
            issued = torch.cat((continuous, u[..., width:]), -1)
            states, _ = model.rollout_tensors(x0, c, issued, clock, emit_code=False)
            y = torch.stack(
                [
                    cls.hand_m(x, c, labels.finger_points, protocol=labels.protocol)
                    for x in states[1:]
                ],
                1,
            )
            return y[torch.arange(len(idx), device=h.device), h - 1]

        return cls.jvp(readout, nominal, v)


@dataclass(frozen=True)
class Atom:
    """One (port, field, h) before sibling and ancestor reduction.

    Keep coordinate sums, not just a batch mean. A single root can straddle
    prefix-length buckets. Joining by lineage must precede coordinate averaging.
    """

    numerator: Tensor  # [B,J_field,P_field,D] sum of finite supervised sibling errors
    denominator: Tensor  # same shape, detached count of eligible siblings
    roots: tuple[tuple, ...]  # H0 lineage per row. First component is the ancestor.


def _atom(
    pred: Rollout,
    y: PredictorTargets,
    field: str,
    error: Tensor,
    valid: Tensor,
    horizons: tuple[int, ...],
) -> dict[str, Atom]:
    """[B,L,H,J,P,D] elementwise losses -> sufficient statistics for each selected h."""
    b, l, h = y.physical_prefix.shape
    if error.shape != valid.shape or error.shape[:3] != (b, l, h) or error.ndim != 6:
        raise ValueError(
            "Expected explicit sibling, time, body, point and coordinate axes"
        )
    known = valid & y.physical_prefix[..., None, None, None]
    # The teacher decides eligibility. Nonfinite *predictions* on known labels
    # must fail the update, never disappear behind a model-side confidence mask.
    sums = error.masked_fill(~known, 0).sum(1)
    counts = known.sum(1)
    ids = tuple(k.lineage for k in pred.root.snapshot.keys[::l])
    port = pred.root.latent.interface
    return {
        f"{port}/{field}/{t}": Atom(sums[:, t - 1], counts[:, t - 1], ids)
        for t in horizons
        if t <= h
    }


def _average(values: Tensor, mask: Tensor, axis: int) -> tuple[Tensor, Tensor]:
    """Remove one axis, returning its masked mean and explicit nonempty flag."""
    count = mask.sum(axis)
    return values.masked_fill(~mask, 0).sum(axis) / count.clamp_min(1), count > 0


def _merge_keys(
    keys: tuple, sums: Tensor, counts: Tensor
) -> tuple[tuple, Tensor, Tensor]:
    """Join repeated roots or parents along axis zero. Preserve all trailing axes."""
    unique = dict.fromkeys(keys)
    if len(unique) == len(keys):
        return keys, sums, counts
    lookup = {key: i for i, key in enumerate(unique)}
    index = torch.tensor([lookup[k] for k in keys], device=sums.device)

    def group(x: Tensor) -> Tensor:
        """Add rows with a common index, retaining gradients of every numerator."""
        return x.new_zeros((len(unique), *x.shape[1:])).index_add(0, index, x)

    return tuple(unique), group(sums), group(counts)


def _parent_sum(parts: list[Atom]) -> tuple[Tensor, Tensor]:
    """Return sum of ancestor means and eligible ancestor count for one atomic field."""
    ids, num, den = _merge_keys(
        tuple(k for part in parts for k in part.roots),
        torch.cat([a.numerator for a in parts]),
        torch.cat([a.denominator for a in parts]),
    )
    # First siblings at each coordinate, then coordinates within a point,
    # then points within a body. An origin or COM fallback has one real point.
    x, mask = num / den.clamp_min(1), den > 0
    x, mask = _average(x, mask, -1)
    x, mask = _average(x, mask, -1)
    if x.shape[1] == 19:
        # Equal weight for the environment and hand families when both exist.
        scene, sc_ok = _average(x[:, :16], mask[:, :16], 1)
        hand, hd_ok = _average(x[:, 16:], mask[:, 16:], 1)
        x, mask = torch.stack((scene, hand), 1), torch.stack((sc_ok, hd_ok), 1)
    x, mask = _average(x, mask, 1)
    _, num, den = _merge_keys(tuple(k[0] for k in ids), x, mask.long())
    return (num / den.clamp_min(1)).sum(), (den > 0).sum()


def _boundary(pred: Rollout, field: str) -> Tensor:
    """Stack a DynamicState field as [B,L,K,19,...] including the model's H0."""
    return torch.stack([getattr(x.physical, field) for x in pred.states], 1).unflatten(
        0, pred.query.u.shape[:2]
    )


def _selected_frames(
    pred: Rollout, target: BoundaryTargets
) -> tuple[Tensor, Tensor, Tensor]:
    """Return selected p, v and COM [B,L,K,19,3]. Each uses its own world reference."""
    o = _boundary(pred, "origin_ref")
    v = _boundary(pred, "velocity_ref")
    c = pred.root.snapshot.fixed.com_offset_local.unflatten(0, pred.query.u.shape[:2])
    arm = (
        _boundary(pred, "rotation_ref_from_body") @ c[:, :, None, ..., None]
    ).squeeze(-1)
    com = o + arm
    vcom = v + torch.linalg.cross(_boundary(pred, "omega_ref"), arm)
    return (
        torch.where(target.position_is_com[:, None, None, :, None], com, o),
        torch.where(target.velocity_is_com[:, None, None, :, None], vcom, v),
        com,
    )


def _displacement(predicted: Tensor, label: Label) -> tuple[Tensor, Tensor]:
    """D_h(q)=q_h-q_0 on each side. Require BOTH endpoints for each coordinate."""
    teacher = label.values.detach().masked_fill(~label.valid, 0)
    pred_delta = predicted[:, :, 1:] - predicted[:, :, :1]
    true_delta = teacher[:, :, 1:] - teacher[:, :, :1]
    valid = label.valid[:, :, 1:] & label.valid[:, :, :1]
    return ((pred_delta - true_delta).masked_fill(~valid, 0) / 0.01).square(), valid


def _check_boundary(pred: Rollout, t: BoundaryTargets) -> None:
    """Validate label shapes and visible values independently of prediction quality."""
    if not isinstance(t, BoundaryTargets):
        raise TypeError("A signed BoundaryTargets object is required")
    b, l, h = pred.query.known.shape
    dev = pred.query.u.device
    for name, tail in (
        ("position", (19, 3)),
        ("velocity", (19, 3)),
        ("omega", (19, 3)),
        ("rotation", (19, 3, 3)),
        ("points", (19, 6, 3)),
        ("relative", (16, 3)),
        ("finger_gap", (1,)),
    ):
        lab = getattr(t, name)
        shape = (b, l, h + 1, *tail)
        if (
            lab.values.shape != shape
            or lab.valid.shape != (shape[:-2] if name == "rotation" else shape)
            or lab.valid.dtype != torch.bool
            or lab.values.dtype != torch.float32
            or lab.values.device != dev
            or lab.valid.device != dev
            or not lab.values[lab.valid].isfinite().all()
        ):
            raise ValueError(
                f"Invalid {name} teacher shape, type, device or known value"
            )
    r = t.rotation.values[t.rotation.valid]
    if r.numel() and (
        (r.transpose(-1, -2) @ r - torch.eye(3, device=dev)).abs().amax() > 1e-4
        or (torch.linalg.cross(r[..., 0], r[..., 1]) - r[..., 2]).abs().amax() > 1e-4
    ):
        raise ValueError("Rotation teachers must be proper body-to-world matrices")
    for mask in (t.position_is_com, t.velocity_is_com):
        if mask.shape != (b, 19) or mask.dtype != torch.bool or mask.device != dev:
            raise ValueError("Expected one fixed boolean source choice per body")
    fam = t.trajectory_family
    if (
        fam.shape != (b, 19)
        or fam.dtype != torch.long
        or fam.device != dev
        or (fam < 0).any()
        or (fam > 3).any()
        or ((fam == TrajectoryFamily.ORIGIN) & t.position_is_com).any()
        or ((fam == TrajectoryFamily.CENTER_OF_MASS) & ~t.position_is_com).any()
    ):
        raise ValueError("Trajectory family must agree with position provenance")
    ids = t.finger_points
    if (
        ids.shape != (b, 2)
        or ids.dtype != torch.long
        or ids.device != dev
        or ((ids < -1) | (ids >= 6)).any()
        or ((ids < 0).any(1) & t.finger_gap.valid.flatten(1).any(1)).any()
    ):
        raise ValueError("Gap requires two fixed material point IDs")


@dataclass(frozen=True)
class LossTerms:
    """Global, already normalized scalars. Absent terms are None, never measured zeros."""

    state: Tensor
    trajectory: Tensor
    code: Tensor | None = None
    direction: Tensor | None = None


class PredictorLoss(nn.Module):
    """Separate physical, trajectory, interval and sparse derivative risks.

    Physical targets use frozen root bindings. Each atom is keyed by source,
    field and horizon. Directional supervision is sparse and source-gated.
    Never renormalize base losses by the number of enabled auxiliary tasks.
    """

    def __init__(
        self,
        run: Run,
        *,
        horizons: tuple[int, ...] = (1, 2, 4, 8),
        source_weights: dict[str, float] | None = None,
    ):
        """Set supported supervision boundaries and optional fixed per-port weights.

        All microbatches in one optimizer update share these settings. last_counts
        maps each atomic field to its eligible ancestor count after reduction.
        """
        super().__init__()
        self.run = Run(run)
        if (
            not horizons
            or len(set(horizons)) != len(horizons)
            or any(type(h) is not int or not 1 <= h <= 8 for h in horizons)
        ):
            raise ValueError("Distinct control boundaries in 1..8 required")
        if source_weights is not None and (
            not source_weights
            or any(not math.isfinite(w) or w <= 0 for w in source_weights.values())
        ):
            raise ValueError("Expected positive source weights")
        self.horizons = horizons
        self.source_weights = None if source_weights is None else dict(source_weights)
        self.last_counts = {}

    def state_atoms(self, pred: Rollout, y: PredictorTargets) -> dict[str, Atom]:
        """H>0 physical labels -> independent atoms, including future palm/fingers.

        L3D = .4 Huber(do/.01m) + .2 ||Rhat-R*S||_F^2/(8 sin(.05)^2)
            + .2 Huber(dv/.10 m/s) + .2 Huber(dw/1 rad/s).
        Huber knee 1. Use COM readouts only when signed as COM. No H0 loss.
        """
        t = y.boundary
        pos, vel, _ = _selected_frames(pred, t)
        omega = _boundary(pred, "omega_ref")
        result = {}
        for name, p, lab, scale in (
            ("position", pos, t.position, 0.01),
            ("velocity", vel, t.velocity, 0.10),
            ("omega", omega, t.omega, 1.0),
        ):
            valid = lab.valid[:, :, 1:]
            # Huber with a unit knee after SI normalization. Never take arithmetic
            # on missing NaN teachers or let teacher tensors acquire a gradient.
            diff = (
                p[:, :, 1:] - lab.values[:, :, 1:].detach().masked_fill(~valid, 0)
            ).masked_fill(~valid, 0) / scale
            err = F.huber_loss(
                diff, torch.zeros_like(diff), reduction="none", delta=1.0
            )
            result.update(
                _atom(
                    pred, y, name, err.unsqueeze(-2), valid.unsqueeze(-2), self.horizons
                )
            )
        ok = t.rotation.valid[:, :, 1:]
        r = _boundary(pred, "rotation_ref_from_body")[:, :, 1:]
        target = (
            t.rotation.values[:, :, 1:].detach().masked_fill(~ok[..., None, None], 0)
        )
        # R* already includes the root symmetry. One angular error per body.
        rot = (r - target).square().sum((-2, -1)) / (8 * math.sin(0.05) ** 2)
        result.update(
            _atom(
                pred,
                y,
                "rotation",
                rot[..., None, None],
                ok[..., None, None],
                self.horizons,
            )
        )
        return result

    def trajectory_atoms(self, pred: Rollout, y: PredictorTargets) -> dict[str, Atom]:
        """Use D_h(q)=q_h-q_0 independently on predicted and actual boundaries.

        LT=.5*MSE(delta point/.01m)+.25*MSE(delta palm-relative/.01m)
           +.25*MSE(delta gap/.01m). One point family per body or a signed
        origin or COM fallback. Missing gap never doubles the relative coefficient.
        """
        t = y.boundary
        pos, _, com = _selected_frames(pred, t)
        points = pred.trajectory()  # [B,L,K,19,6,3] in world metres
        ep, mp = _displacement(points, t.points)
        eo, mo = _displacement(pos, t.position)
        # Exactly one family per body. No sixfold count for an origin or COM.
        family = t.trajectory_family[:, None, None, :, None, None]
        use = family == TrajectoryFamily.MATERIAL_POINT
        fallback = (family == TrajectoryFamily.ORIGIN) | (
            family == TrajectoryFamily.CENTER_OF_MASS
        )
        ep = torch.cat((ep, eo.unsqueeze(-2)), -2)
        mp = torch.cat((mp & use, mo.unsqueeze(-2) & fallback), -2)
        out = _atom(pred, y, "point", ep, mp, self.horizons)
        palm = _boundary(pred, "origin_ref")[:, :, :, 16:17]
        rotation = _boundary(pred, "rotation_ref_from_body")[:, :, :, 16]
        # Relative coordinates use the palm at EACH boundary. Include transport
        # from its time-varying orientation in the action derivative.
        relative = (com[:, :, :, :16] - palm) @ rotation
        er, mr = _displacement(relative, t.relative)
        out.update(
            _atom(
                pred, y, "relative", er.unsqueeze(-2), mr.unsqueeze(-2), self.horizons
            )
        )
        ids = t.finger_points.clamp_min(0)[:, None, None, :, None, None]
        tips = (
            points[:, :, :, 17:19]
            .gather(-2, ids.expand(*points.shape[:3], 2, 1, 3))
            .squeeze(-2)
        )
        gap = torch.linalg.vector_norm(
            tips[..., 0, :] - tips[..., 1, :], dim=-1, keepdim=True
        )
        eg, mg = _displacement(gap, t.finger_gap)
        out.update(
            _atom(
                pred, y, "gap", eg[..., None, None], mg[..., None, None], self.horizons
            )
        )
        return out

    def code_atoms(self, pred: Rollout, y: PredictorTargets) -> dict[str, Atom]:
        """All k=0..H-1. LC=mean_valid(softplus(logit)-label*logit).

        Multilabel events, one contribution per eligible predicate and edge.
        Use signed interval coverage independently of endpoint visibility.
        """
        out = {}
        ticks = tuple(range(1, len(pred.events) + 1))
        for name, logits, label, valid in event_fields(pred, y):
            # BCE(s,y)=softplus(s)-y*s. Mask BEFORE evaluation so even a
            # NaN in censored storage cannot poison the backward pass.
            loss = F.binary_cross_entropy_with_logits(
                logits.masked_fill(~valid, 0),
                label.masked_fill(~valid, 0),
                reduction="none",
            )
            out.update(
                _atom(
                    pred,
                    y,
                    "code_" + name,
                    loss[..., None, None],
                    valid[..., None, None],
                    ticks,
                )
            )
        return out

    def direction_atoms(self, jv: Tensor, y: HandDirections) -> dict[str, Atom]:
        """[D,9/15] -> LJ=mean_valid(((2*a[:,None]*Jv-delta_m*)/.001m)^2).

        Stop gradients through teachers. Only approved continuous hand rows.
        Plus/minus 2a check smoothness and do not count as extra J targets.
        The 15D protocol must reduce palm, levers and fingers as separate
        families. Do not let six extra coordinates dilute the 9D objective.
        """
        if jv.shape != y.delta_m.values.shape or jv.shape != (
            len(y.receipts),
            y.protocol.width,
        ):
            raise ValueError("Incorrect direction shape or missing physical receipts")
        if not len(jv):
            raise ValueError("Empty direction batch")
        mask = y.delta_m.valid
        if not mask.any(-1).all() or not torch.isfinite(jv[mask]).all():
            raise ValueError("Nonfinite or empty supervised directional prediction")
        # D directional rows. Convert the native derivative (m/input unit)
        # to the small-dose *full* displacement in m. No factor of 2a twice.
        estimate = jv.float().masked_fill(~mask, 0)
        observed = y.delta_m.values.detach().masked_fill(~mask, 0)
        error = ((2 * y.dose.detach()[:, None] * estimate - observed) / 0.001).square()
        # Weight palm translation, optional combined rotation levers and
        # combined local finger shape equally when present. Each family first
        # averages valid axes within a vector, then valid 3-vectors. A hidden
        # coordinate never changes another direction's effective weight.
        vectors, ok = _average(
            error.unflatten(1, (-1, 3)), mask.unflatten(1, (-1, 3)), 2
        )
        sections = [slice(0, 1), slice(-2, None)]
        if y.protocol.width == 15:
            sections.insert(1, slice(1, 3))
        means, flags = zip(
            *(_average(vectors[:, s], ok[:, s], 1) for s in sections), strict=True
        )
        values, good = _average(torch.stack(means, 1), torch.stack(flags, 1), 1)
        # One row = one direction at one root and horizon. _parent_sum
        # averages directions within each root before distinct roots/parents.
        port = y.receipts[0][0].interface
        out = {}
        for h in (1, 2):
            pick = (y.horizon == h).nonzero().flatten()
            if pick.numel() and h in self.horizons:
                roots = tuple(y.receipts[i][0].lineage for i in pick.tolist())
                out[f"{port}/direction/{h}"] = Atom(
                    values[pick, None, None, None],
                    good[pick, None, None, None].long(),
                    roots,
                )
        return out

    def forward(
        self,
        model: Predictor,
        pred: Rollout,
        y: PredictorTargets,
        *,
        code_scheduled: bool | None = None,
    ) -> dict[str, Atom]:
        """Collect exactly one physical microbatch plus its eligible auxiliary terms.

        Standalone Code calls require interval evidence by default. Mixed updates
        explicitly skip Code on other sources. An absent term contributes no
        denominator. The *global* update must still cover every scheduled task.
        """
        use_code = self.run.code if code_scheduled is None else code_scheduled
        if type(use_code) is not bool or (use_code and not self.run.code):
            raise ValueError("Incompatible Code schedule")
        if self.run.code and not use_code and (y.events is not None or pred.events):
            raise ValueError("Unscheduled Code must have no labels or logits")
        if model.cfg.run != self.run:
            raise ValueError("Loss and predictor must use the same run")
        if len(y.keys) != len(pred.states) - 1:
            raise ValueError("One set of receipts per predicted boundary required")
        _, siblings, _ = pred.query.known.shape
        observed = pred.root.snapshot.keys[::siblings]
        if y.binding.root_ids != tuple(k.root for k in observed) or (
            y.binding.lineage
            and y.binding.lineage != tuple(k.lineage for k in observed)
        ):
            raise ValueError("H0 binding does not match queried roots")
        ok = y.physical_prefix
        if (
            ok.shape != pred.query.known.shape
            or ok.dtype != torch.bool
            or (ok[..., 1:] & ~ok[..., :-1]).any()
        ):
            raise ValueError(
                "Physical supervision requires a contiguous boolean prefix"
            )
        for h, keys in enumerate(y.keys, 1):
            pred.check_keys(h, keys)
            if any(
                k.branch != k1.branch for k, k1 in zip(keys, y.keys[0], strict=True)
            ):
                raise ValueError("Branch changed inside a recorded prefix")
        if use_code and (y.events is None or len(pred.events) != len(y.keys)):
            raise ValueError(
                "Code group requires interval predictions and a signed schema"
            )
        if self.run.jacobian and y.directions is not None:
            if any(k.source_version.startswith("D293_fit/") for k in observed):
                raise ValueError("D293_fit has no signed physical action directions")
            y.directions.check_receipts(y, pred.query)
        _check_boundary(pred, y.boundary)
        if (
            self.run.jacobian
            and y.directions is not None
            and any(k.source_version.startswith("TJ3/") for k in observed)
        ):
            # TJ3 permits local supervision only on physical starts. Reject
            # an ordinary visual-only H0 even if its receipts were copied.
            s = pred.states[0].physical
            for field, lab in (
                (s.origin_ref, y.boundary.position),
                (s.rotation_ref_from_body, y.boundary.rotation),
                (s.velocity_ref, y.boundary.velocity),
                (s.omega_ref, y.boundary.omega),
            ):
                known = lab.valid[:, :, 0, :16].flatten(0, 1)
                target = lab.values[:, :, 0, :16].flatten(0, 1)
                complete = known.reshape(*known.shape[:2], -1).all(-1)
                if (complete.sum(-1) != 5).any() or not torch.equal(
                    field[:, :16][known], target[known]
                ):
                    raise ValueError(
                        "TJ3 directions require the matched physical start"
                    )
        atoms = self.state_atoms(pred, y) | self.trajectory_atoms(pred, y)
        if use_code:
            atoms.update(self.code_atoms(pred, y))
        if self.run.jacobian and y.directions is not None:
            jv = Sensitivity.hand_jvp(model, pred, y.directions)
            atoms.update(self.direction_atoms(jv, y.directions))
        return atoms

    def update_terms(
        self,
        model: Predictor,
        batches: list[tuple[StepRoot, CommandBatch, PredictorTargets]],
        *,
        direction_scheduled: bool,
    ) -> LossTerms:
        """Run one factorial update over homogeneous, independently signed buckets.

        Each triple contains B observed H0 roots, native [B,L,H,A] commands
        and H+1 boundary labels. Optional Code [B,L,H,...] and J [D,9/15]
        may share a triple only when both refer to that exact execution.
        Across sources they contribute distinct statistics to the same update.
        Never zip unrelated mothers into a fabricated joint example. Physical
        labels count once even when both optional objectives are present.
        No optimizer or scheduler is advanced here. Call objective once.
        """
        parts = []
        seen = set()
        for root, query, target in batches:
            # All four arms can use one immutable manifest. Only selected
            # teachers are projected; no mask or target is ever read by F.
            use_code = self.run.code and target.events is not None
            if use_code and target.events.receipts != target.keys:
                raise ValueError("Missing or misaligned Code receipts")
            if not target.keys:
                raise ValueError("Missing executed prefix receipts")
            # Reusing a physical branch in separate Code and J buckets would
            # count its state supervision twice. Require a single fused triple.
            for key in target.keys[0]:
                identity = (key.lineage, key.branch)
                if identity in seen:
                    raise ValueError("Duplicate branch in joint update")
                seen.add(identity)
            y = replace(
                target,
                events=target.events if use_code else None,
                directions=target.directions if self.run.jacobian else None,
            )
            pred = model(root, query, emit_code=use_code)
            parts.append(self(model, pred, y, code_scheduled=use_code))
        return self.reduce_update(parts, direction_scheduled=direction_scheduled)

    def reduce_update(
        self, microbatches: list[dict[str, Atom]], *, direction_scheduled: bool
    ) -> LossTerms:
        """Merge one global update, including repeated ancestors and uneven ranks.

        Reduce siblings per valid coordinate before coordinates/points/bodies,
        hand vs environment, roots and parents. Keep each parent's complete
        group on one worker. An empty rank needs a connected zero-mask batch.
        For DDP use R*n_local/stopgrad(sum_r den_r) per eligible atom. Reject
        empty required terms before AdamW, EMA, warmup or any clock advances.
        """
        if direction_scheduled and not self.run.jacobian:
            raise ValueError("Direction updates are exclusive to J runs")

        # Keys encode port / field / boundary. Gather only metadata across ranks.
        # A complete ancestor belongs to one worker, including all its buckets.
        table = {}
        for micro in microbatches:
            for key, part in micro.items():
                table.setdefault(key, []).append(part)
        count = 1
        names = set(table)
        if dist.is_initialized():
            count = dist.get_world_size()
            owned = {
                (key.split("/")[0], r[0])
                for key, parts in table.items()
                for a in parts
                for r in a.roots
            }
            reports = [None] * count
            dist.all_gather_object(reports, (names, owned))
            all_owned = set()
            for keys, owners in reports:
                if not keys:
                    raise ValueError(
                        "Empty rank needs a connected zero-mask batch on every worker"
                    )
                if all_owned & owners:
                    raise ValueError(
                        "Partition at ancestor granularity before DDP reduction"
                    )
                all_owned.update(owners)
                names.update(keys)
        if not table:
            raise ValueError("Empty update: skip the optimizer, EMA and scheduler")
        # An event-only microbatch can come first. A zero from that head
        # would silently connect the base objective to Code on missing gap /
        # relative terms. Anchor a distributed dummy only to physical F.
        first = next(
            (
                parts[0].numerator
                for key, parts in table.items()
                if key.split("/")[1] == "position"
            ),
            next(iter(table.values()))[0].numerator,
        )
        names = sorted(names)
        zero = first.sum() * 0
        pairs = [
            _parent_sum(table[name]) if name in table else (zero, zero.detach())
            for name in names
        ]
        # Pack only detached values for collective communication. A differentiable
        # stack across tasks also creates a zero-gradient path from LJ to Code.
        # That makes unused Code parameters look active to a decaying optimizer.
        num = torch.stack([pair[0].detach() for pair in pairs])
        den = torch.stack([pair[1] for pair in pairs]).to(num).detach()
        if count > 1:
            totals = torch.stack((num, den))
            dist.all_reduce(totals)
            num, den = totals.unbind(0)
        if not num.isfinite().all():
            raise ValueError("Nonfinite physical prediction on a supervised coordinate")
        self.last_counts = dict(zip(names, map(int, den.tolist()), strict=True))
        # Reconnect each scalar to its own local graph only. The factor R
        # cancels DDP's gradient averaging. Missing ranks contribute zero.
        means = [
            (n if count == 1 else num[i] + (n - n.detach()) * count)
            / den[i].clamp_min(1)
            for i, (n, _) in enumerate(pairs)
        ]
        by_field = {}
        for name, value in zip(names, means, strict=True):
            if self.last_counts[name]:
                port, field, h = name.split("/")
                by_field.setdefault(field, {}).setdefault(int(h), {})[port] = value
        if "position" not in by_field or "point" not in by_field:
            raise ValueError("Empty mandatory position or trajectory supervision")
        if self.source_weights is not None:
            for field in ("position", "point"):
                seen = {p for group in by_field[field].values() for p in group}
                if set(self.source_weights) != seen:
                    raise ValueError(
                        "An update must cover the configured physical sources"
                    )

        def risk(field: str) -> Tensor:
            """Combine eligible sources within each h, then equal-weight supported h."""
            levels = []
            for sources in by_field.get(field, {}).values():
                weights = {
                    p: (1.0 if self.source_weights is None else self.source_weights[p])
                    for p in sources
                }
                levels.append(
                    sum(weights[p] * v for p, v in sources.items())
                    / sum(weights.values())
                )
            # Missing optional fields are absent from last_counts' positive set.
            # Their weights are never reassigned to another term.
            # No global support: no gradient path and no coefficient transfer.
            return torch.stack(levels).mean() if levels else num.new_zeros(())

        state = 0.4 * risk("position") + 0.2 * (
            risk("rotation") + risk("velocity") + risk("omega")
        )
        trajectory = 0.5 * risk("point") + 0.25 * risk("relative") + 0.25 * risk("gap")
        code = None
        if self.run.code:
            # Keep port weights independent of the number of predicates.
            # Equal eligible ticks within a predicate, then predicates within
            # each port. Missing labels never become zero BCE contributions.
            groups = {}
            for field, levels in by_field.items():
                if field.startswith("code_"):
                    for ports in levels.values():
                        for port, value in ports.items():
                            groups.setdefault(port, {}).setdefault(field, []).append(
                                value
                            )
            if not groups:
                raise ValueError("Empty Code supervision for this update")
            weights = self.source_weights or dict.fromkeys(groups, 1.0)
            if set(groups) - set(weights):
                raise ValueError("Unconfigured Code source")
            per_port = {
                p: torch.stack(
                    [torch.stack(v).mean() for v in predicates.values()]
                ).mean()
                for p, predicates in groups.items()
            }
            code = sum(weights[p] * v for p, v in per_port.items()) / sum(
                weights[p] for p in groups
            )
        if direction_scheduled != ("direction" in by_field):
            raise ValueError("Empty scheduled or unexpected direction supervision")
        direction = risk("direction") if direction_scheduled else None
        return LossTerms(state, trajectory, code, direction)

    def use_direction_loss(self, *, has_signed_forks: bool) -> bool:
        """The data manifest may contain signed forks in every cell of the factorial."""
        return self.run.jacobian and has_signed_forks

    def objective(
        self, t: LossTerms, *, direction_scheduled: bool, aux_scale: float = 1.0
    ) -> Tensor:
        """Normalized scalar objective. Warm C,J together, keep base coefficients fixed.

        A sparse J group can have ordinary updates with no assigned directions.
        A run with no actual J updates cannot be reported as a J experiment.
        """
        if not 0 <= aux_scale <= 1 or (direction_scheduled and not self.run.jacobian):
            raise ValueError("Invalid warmup or direction schedule")
        if self.run.code != (t.code is not None) or direction_scheduled != (
            t.direction is not None
        ):
            raise ValueError("Missing required term or an unauthorized auxiliary loss")
        terms = (t.state, t.trajectory, t.code, t.direction)
        if any(x.ndim != 0 or not x.isfinite() for x in terms if x is not None):
            raise ValueError("Expected finite global scalar losses")
        total = t.state + t.trajectory
        if t.code is not None:
            total = total + 0.1 * aux_scale * t.code
        if t.direction is not None:
            total = total + 0.1 * aux_scale * t.direction
        return total
