"""Training-only utilities for the EX-WM representation. No future context enters Z.

The probe is disposable. It measures whether a common state can support different
action outcomes. The Stage 0 runner fits one L3 interface at a time on CPU.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .decoder import DecoderLossConfig
from .latent_formation import StructuredLatent

HORIZONS = (1, 2, 4, 8)
STATE = ("origin_ref", "rotation", "velocity_ref", "omega_ref", "existence")


@torch.no_grad()
def fit_workspace_world_m(origins: Tensor) -> tuple[float, float, float]:
    """Minimax axis-aligned prior from valid training origins [frames, objects, 3].

    Call once on the disjoint calibration subset in metres. Store the returned
    tuple with the formation config. Never estimate it on a query window, an
    evaluation set or in forward(). No centering is applied to measured fields.
    """
    if (
        origins.ndim != 3
        or origins.shape[-1] != 3
        or not origins.numel()
        or not origins.is_floating_point()
        or not origins.isfinite().all()
    ):
        raise ValueError("Expected finite training origins in world metres")
    low, high = origins.double().reshape(-1, 3).aminmax(dim=0)
    return tuple(((high + low) / 2).tolist())


def representation_loss_config() -> DecoderLossConfig:
    """Equal weight per physical field. Fail closed if any required term is absent."""
    terms = (*STATE, "patch_features")
    return DecoderLossConfig(
        reduction="active_mean",
        physical_scales=(
            ("origin_ref", 0.01),
            ("velocity_ref", 0.1),
            ("omega_ref", 1.0),
        ),
        term_weights=tuple((term, 1.0) for term in terms),
        required_terms=terms,
    )


@torch.no_grad()
def fit_fields(normalizer, values: Tensor, valid: Tensor) -> None:
    """Fit [B,S,D] continuous fields on training windows only. Ignore missing effort.

    Constant or absent coordinates keep unit scale. The robot's native state and
    commands remain untouched for physical computation and timing checks.
    """
    if valid.dtype != torch.bool or valid.shape != values.shape or values.ndim != 3:
        raise ValueError("Expected per-coordinate validity")
    count = valid.sum((0, 1)).clamp_min(1)
    center = values.masked_fill(~valid, 0).sum((0, 1)) / count
    var = (values - center).masked_fill(~valid, 0).square().sum((0, 1)) / count
    scale = torch.where(var > 1e-12, var.sqrt(), torch.ones_like(var))
    normalizer.set_stats(center, scale)


class ResponseProbe(nn.Module):
    """Shared slot readout. No true IDs, existence, support labels or actions in Z.

    Read an L3 root [B,32,96] and queries [B,K,8,4] in metres. Return all 16
    environment displacements [B,K,4,16,3] in world metres at h=1,2,4,8.
    Each query is independent. Future action coordinates are replaced by zero
    before any learned operation. The prefix bits distinguish waiting from padding.
    """

    def __init__(self, width: int = 128):
        super().__init__()
        self.register_buffer(
            "prefix", torch.arange(8)[None] < torch.tensor(HORIZONS)[:, None]
        )
        self.root = nn.Linear(96 * 4, width)
        self.motion = nn.Linear(8 * 4 + 8, width)
        self.read = nn.Sequential(
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3)
        )

    def forward(self, z: StructuredLatent, u: Tensor) -> Tensor:
        if z.interface not in ("L3_P", "L3_R1") or z.reference_frame != "world":
            raise ValueError("L3 world frame required")
        if u.ndim != 4 or u.shape[2:] != (8, 4) or len(z.values) != len(u):
            raise ValueError("Expected commands [B,K,8,4]")
        b, k = u.shape[:2]
        obj = z.entities.values
        others = (obj.sum(1, keepdim=True) - obj) / 15
        robot = z.values[:, 24:28].mean(1, keepdim=True)
        ctx = z.context.mean(1, keepdim=True)
        x = torch.cat((obj, others, robot.expand_as(obj), ctx.expand_as(obj)), -1)
        m = self.prefix.expand(b, k, -1, -1)
        # Fixed numerical units, 1 cm per command unit and 5 cm per output unit.
        a = (u[:, :, None] / 0.01).masked_fill(~m[..., None], 0).flatten(-2)
        action = self.motion(torch.cat((a, m.to(a.dtype)), -1))
        return 0.05 * self.read(self.root(x)[:, None, None] + action[..., None, :])


def branch_loss(error: Tensor, valid: Tensor, beta: float = 1.0) -> Tensor:
    """Mean within each root after same-coordinate branch decomposition.

    error and valid [B,K,H,J,3]. No branch contributes outside its valid prefix.
    Equalize roots, horizons, objects and coordinates independently of padding.
    """
    if (
        error.ndim != 5
        or error.shape != valid.shape
        or valid.dtype != torch.bool
        or not 0 < beta < float("inf")
        or not valid.any()
    ):
        raise ValueError("Expected nonempty masked branch supervision")
    e = error.masked_fill(~valid, 0)
    n = valid.sum(1)
    mu = e.sum(1) / n.clamp_min(1)
    v = (e - mu[:, None]).masked_fill(~valid, 0).square().sum(1) / n.clamp_min(1)
    loss, ok = mu.square() + beta * v, n > 0
    for _ in range(3):
        loss = loss.masked_fill(~ok, 0).sum(-1) / ok.sum(-1).clamp_min(1)
        ok = ok.any(-1)
    return loss[ok].mean()


def sparse_binding_loss(
    assignment: Tensor, slot: Tensor, visible: Tensor, xy: Tensor
) -> Tensor:
    """Pre-gate ownership at confirmed H0 material points (training only).

    assignment [B,20,V*12*12], slot [B,16] with -1 for a rejected match,
    visible [B,V,16,A], xy [B,V,16,A,2] in original 48x48 pixel centres.
    Tie each point to its actual stride-four cell. Do not infer negatives from
    occluded points, internal anchors or the rest of the image.
    """
    b, views, entities, anchors = visible.shape
    if (
        assignment.shape != (b, 20, views * 144)
        or slot.shape != (b, 16)
        or entities != 16
        or xy.shape != (*visible.shape, 2)
        or visible.dtype != torch.bool
    ):
        raise ValueError("Expected aligned L3 root geometry and final assignment")
    ok = visible & ((xy >= 0) & (xy <= 47)).all(-1) & (slot[:, None, :, None] >= 0)
    if not ok.any():
        raise ValueError("No visible matched material points")
    i, v, j, a = ok.nonzero(as_tuple=True)
    x, y = ((xy[i, v, j, a] + 0.5) / 4).floor().long().unbind(-1)
    logp = assignment[i, slot[i, j], v * 144 + y * 12 + x].clamp_min(1e-12).log()
    # One loss per object, then one per root, regardless of visible point count.
    per = assignment.new_zeros(b, views, entities, anchors)
    per[i, v, j, a] = -logp
    n = ok.sum((1, 3))
    obj = per.sum((1, 3)) / n.clamp_min(1)
    total = (n > 0).sum(1)
    return (obj.sum(1) / total.clamp_min(1))[total > 0].mean()
