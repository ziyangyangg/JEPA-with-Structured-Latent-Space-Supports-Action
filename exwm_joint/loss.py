"""Post-generation D293 supervision. No clean, noisy or embedded label reaches Joint."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import torch
from torch.nn import functional as F

from exwm_core.bridge.binding import bind
from exwm_core.bridge.manifest import require
from exwm_core.model.predictor_data import G0Adapter
from exwm_core.model.predictor_v9 import Run

WEIGHTS = {
    "arm": 1.0,
    "jaw": 1.0,
    "objects": 1.0,
    "hand": 0.5,
    "rotation": 0.25,
    "velocity": 0.25,
    "omega": 0.25,
    "contact": 0.5,
    "visual": 1.0,
}


def signed_targets(root, r, run=Run.GC1):
    """Verify every command-prefix digest and time key, then match H0 slots once to assemble masked PredictorTargets."""
    b, n, h = r.query.validate(root)
    require(
        n == 1
        and h in (2, 8)
        and r.observed == root.snapshot.keys
        and root.latent.interface == "D293_OSC"
        and r.query.execution_order == ("issued",) * b
        and len(r.keys) == h
        and r.prefix.shape == (b, 1, h)
        and r.prefix.dtype == torch.bool
        and r.prefix.all()
        and r.events is not None
        and r.events.receipts == r.keys
        and not r.query.u.requires_grad,
        "unsigned joint target",
    )
    u = r.query.u[:, 0].cpu().contiguous().numpy().astype("<f4", copy=False)
    for step, keys in enumerate(r.keys, 1):
        expected = tuple(
            replace(
                k,
                branch="issued",
                horizon=step,
                command_digest=sha256(row[:step].tobytes()).hexdigest(),
            )
            for k, row in zip(r.observed, u, strict=True)
        )
        require(keys == expected, "command prefix or physical identity mismatch")
    return G0Adapter().assemble(bind(root, r.h0()), r.query, r, run=run)


def reduce_root(v, mask):
    """Each root receives its own masked mean. Unsupported coordinates add no gradient."""
    mask = mask.expand_as(v)
    n = mask.flatten(1).sum(1)
    return (v.masked_fill(~mask, 0).flatten(1).sum(1) / n.clamp_min(1)).mean()


def joint_loss(p, records, future, arm_scale, *, variant="main"):
    """Compare a generated Proposal against H2 or H8 records and frozen visual endpoints. Return scalar loss and detached term values."""
    goal = p.goal
    y = signed_targets(goal.root, records)
    b, _, h, _ = records.query.u.shape
    u = records.query.u[:, 0]
    require(
        p.arm.shape == (b, 8, 6)
        and p.close_logit.shape == (b, 8)
        and arm_scale.shape == (6,)
        and (arm_scale > 0).all()
        and torch.isfinite(arm_scale).all()
        and (u.abs() <= 1).all(),
        "bad supervised action",
    )
    terms = {}
    terms["arm"] = F.smooth_l1_loss(p.arm[:, :h] / arm_scale, u[..., :6] / arm_scale)
    terms["jaw"] = F.binary_cross_entropy_with_logits(
        p.close_logit[:, :h], (u[..., 6] > 0).float()
    )
    t = y.boundary
    require(
        not t.position_is_com.any() and not t.velocity_is_com.any(),
        "D293 origin targets only",
    )
    states = [s.physical for s in goal.states[: h + 1]]

    def error(field, label, scale, *, delta=False):
        """Compute per-coordinate Smooth L1 and validity over boundaries 1..h with optional H0 displacement subtraction."""
        pred = torch.stack([getattr(s, field) for s in states], 1)
        ok = label.valid[:, 0]
        while ok.ndim < pred.ndim:
            ok = ok.unsqueeze(-1)
        actual = label.values[:, 0].masked_fill(~ok, 0)
        if delta:
            pred = pred - pred[:, :1]
            actual = actual - actual[:, :1]
            ok = ok & ok[:, :1]
        return F.smooth_l1_loss(
            pred[:, 1:] / scale, actual[:, 1:] / scale, reduction="none"
        ), ok[:, 1:]

    value, mask = error("origin_ref", t.position, 0.01, delta=True)
    terms["objects"] = reduce_root(value[:, :, :16], mask[:, :, :16])
    terms["hand"] = reduce_root(value[:, :, 16:], mask[:, :, 16:])
    for key, attr, scale in [
        ("rotation", "rotation_ref_from_body", 0.1),
        ("velocity", "velocity_ref", 0.1),
        ("omega", "omega_ref", 1.0),
    ]:
        v, m = error(attr, getattr(t, key), scale)
        if key == "rotation":
            m = m & goal.root.rotation_ok[:, None, :, None, None]
        terms[key] = reduce_root(v, m)
    e = y.events.global_events
    logit = torch.stack([event.global_events for event in goal.events[:h]], 1)
    valid = e.valid[:, 0]
    target = e.values[:, 0].masked_fill(~valid, 0).float()
    terms["contact"] = reduce_root(
        F.binary_cross_entropy_with_logits(logit, target, reduction="none"), valid
    )
    require(set(future) == {2, h}, "expected exact future endpoints")
    losses = []
    from .data import FutureTeacher

    for end, item in sorted(future.items()):
        require(
            isinstance(item, FutureTeacher) and item.keys == records.keys[end - 1],
            "future teacher key mismatch",
        )
        target = item.values
        z = goal.latent(end)[:, 0, :8]
        require(
            target.shape == z.shape
            and not target.requires_grad
            and torch.isfinite(target).all(),
            "invalid future teacher",
        )
        losses.append(F.smooth_l1_loss(z, target))
    terms["visual"] = torch.stack(losses).mean()
    from .variants import loss_weights

    weights = loss_weights(variant)
    total = sum(weights[k] * v for k, v in terms.items())
    if not torch.isfinite(total):
        raise FloatingPointError("invalid loss")
    return total, {k: v.detach() for k, v in terms.items()}
