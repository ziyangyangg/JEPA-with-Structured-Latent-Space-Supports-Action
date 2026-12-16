"""M1 supervision only. No teachers enter the transition or observation encoder.

All tensors are in H0-bound slot order and world coordinates. A sparse teacher
may mask individual coordinates. Root and parent grouping is independent of
branch multiplicity. This replaces, rather than adds to, decoder audit metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .decoder import ForecastFrame, SampleKey
from .predictor import StepRoot, control_scales


@dataclass(frozen=True)
class StepTargets:
    keys: tuple[SampleKey, ...]  # H1 with digest of the true issued query
    position: Tensor  # [B,2,J,3] H0 and H1 body origin, m
    rotation: Tensor  # [B,2,J,3,3] body -> world, fixed H0 representative
    velocity: Tensor  # [B,2,J,3] world velocity of origin, m/s
    omega: Tensor  # [B,2,J,3] world angular velocity, rad/s
    valid: Tensor  # bool [B,J,4,3] pos, R (whole), v, omega; teacher only
    control: Tensor  # [B,38] next feedback, native units
    control_ok: Tensor  # bool [B,38], no deterministic copies
    target: Tensor  # bool [B,J] task objects, not a model input

    def __post_init__(self):
        b = len(self.keys)
        for x, shape in [
            (self.position, (b, 2, 19, 3)),
            (self.rotation, (b, 2, 19, 3, 3)),
            (self.velocity, (b, 2, 19, 3)),
            (self.omega, (b, 2, 19, 3)),
            (self.valid, (b, 19, 4, 3)),
            (self.control, (b, 38)),
            (self.control_ok, (b, 38)),
            (self.target, (b, 19)),
        ]:
            if x.shape != shape:
                raise ValueError("Wrong H1 layout")
        if any(
            x.dtype != torch.bool for x in (self.control_ok, self.target, self.valid)
        ):
            raise ValueError("Boolean teacher masks required")
        if (
            not b
            or any(k.horizon != 1 for k in self.keys)
            or self.target[:, 16:].any()
            or self.control_ok[:, 18:22].any()
            or self.control_ok[:, 31:].any()
            or (self.valid[:, :, 1] != self.valid[:, :, 1, :1]).any()
        ):
            raise ValueError(
                "Illegal teacher role, partial SO(3), or deterministic feedback"
            )


@dataclass(frozen=True)
class LossReport:
    total: Tensor | None
    terms: dict[str, Tensor]
    counts: dict[
        str, tuple[int, int, int, int]
    ]  # coordinates, entities, roots, parents
    groups: dict[str, Tensor]


def _index(ids, device):
    table = {}
    return torch.tensor(
        [table.setdefault(k, len(table)) for k in ids], device=device
    ), len(table)


def _average(x, ok, dim):
    n = ok.sum(dim)
    return x.masked_fill(~ok, 0).sum(dim) / n.clamp_min(1), n > 0


def _group(x, ok, g):
    idx, n = g
    count = x.new_zeros(n).scatter_add_(0, idx, ok.to(x))
    sums = x.new_zeros(n).scatter_add_(0, idx, x.masked_fill(~ok, 0))
    return sums / count.clamp_min(1), count > 0


def _clean(x, ok):
    y = x.masked_fill(~ok, 0.0)
    if not y.isfinite().all():
        raise ValueError("Nonfinite eligible physical label or prediction")
    return y


def _huber(x):
    a = x.abs()
    return torch.where(a < 1, 0.5 * x.square(), a - 0.5)


class FutureStateLoss(nn.Module):
    """Equal group weights. Optional relative term is off by default.

    'increment' transports true position and left rotation increments onto
    the estimated H0. This is a diagnostic, never a new model input.
    """

    def __init__(
        self,
        *,
        increment=False,
        relative_weight=0.0,
        position_m=0.005,
        velocity_m_s=0.1,
        omega_rad_s=1.0,
    ):
        super().__init__()
        if not all(
            math.isfinite(v) and v > 0 for v in (position_m, velocity_m_s, omega_rad_s)
        ):
            raise ValueError("Explicit positive physical scales required")
        if not math.isfinite(relative_weight) or relative_weight < 0:
            raise ValueError("Invalid weight")
        self.increment, self.relative_weight = increment, relative_weight
        self.scales = (position_m, velocity_m_s, omega_rad_s)

    def forward(self, root: StepRoot, out: ForecastFrame, y: StepTargets) -> LossReport:
        if (
            out.horizon != 1
            or y.keys != out.keys
            or out.snapshot is not root.snapshot
            or (y.control_ok & ~root.state.controller_supported).any()
        ):
            raise ValueError("Mismatched teacher, command, controller, or root")
        s = out.state
        device = s.origin_ref.device
        roots = _index([k.lineage for k in y.keys], device)
        parents = _index([k.parent for k in y.keys], device)
        counts, terms, groups = {}, {}, {}

        def add(name, loss, ok):
            # coordinate -> entity -> branch -> root -> independent parent.
            value, valid = _average(loss, ok, -1)
            branch, live = _average(value, valid, -1)
            by_root, root_ok = _group(branch, live, roots)
            # parent is constant within each lineage. Scatter a single parent ID.
            rid = parents[0].new_zeros(roots[1]).scatter_(0, roots[0], parents[0])
            by_parent, parent_ok = _group(by_root, root_ok, (rid, parents[1]))
            counts[name] = (
                int(ok.sum()),
                int(valid.sum()),
                int(root_ok.sum()),
                int(parent_ok.sum()),
            )
            if counts[name][-1]:
                terms[name] = by_parent[parent_ok].mean()

        pos, vscale, wscale = self.scales
        om, rm, vm, wm = y.valid.unbind(2)
        rm = rm[..., 0]
        a = _clean(y.position[:, 1], om)
        r = _clean(y.rotation[:, 1], rm[..., None, None])
        if self.increment:
            a = root.state.origin_ref.detach() + (a - _clean(y.position[:, 0], om))
            r = (
                r
                @ _clean(y.rotation[:, 0], rm[..., None, None]).transpose(-1, -2)
                @ root.state.rotation_ref_from_body.detach()
            )
        error = s.origin_ref - a
        rot = (s.rotation_ref_from_body - r).square().sum((-1, -2)) / 8.0
        for group, j in [("object", slice(16)), ("hand", slice(16, 19))]:
            add(group + "_m", _huber(error[:, j] / pos), om[:, j])
            add(group + "_R", rot[:, j, None], rm[:, j, None])
        for name, p, t, m, scale in [
            ("v", s.velocity_ref, y.velocity[:, 1], vm, vscale),
            ("omega", s.omega_ref, y.omega[:, 1], wm, wscale),
        ]:
            add(name, _huber((p - _clean(t, m)) / scale), m)
        m = y.control_ok
        scales = control_scales(out.fixed.interface).to(s.controller)
        add(
            "control",
            _huber((s.controller - _clean(y.control, m)) / scales)[:, None],
            m[:, None],
        )
        mask = y.target[:, :16, None] & om[:, :16] & om[:, 16:17]
        add("relative", _huber((error[:, :16] - error[:, 16:17]) / pos), mask)
        for group, names in [
            ("object", ("object_m", "object_R")),
            ("hand", ("hand_m", "hand_R")),
            ("velocity", ("v", "omega")),
            ("controller", ("control",)),
            ("relative", ("relative",)),
        ]:
            values = [terms[k] for k in names if k in terms]
            if values:
                groups[group] = torch.stack(values).mean()
        active = [x for g, x in groups.items() if g != "relative"]
        if self.relative_weight and "relative" in groups:
            active.append(self.relative_weight * groups["relative"])
        return LossReport(
            torch.stack(active).sum() if active else None, terms, counts, groups
        )
