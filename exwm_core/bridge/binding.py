"""Deterministic tie handling for the existing matcher. All transformations are teacher-side."""

from dataclasses import replace

import torch

from ..model.predictor_data import G0Adapter
from .manifest import require


@torch.no_grad()
def bind(root, t):
    """Make equal-cost assignments invariant to input teacher order using H0-only SI coordinates.
    Undo the sort on all outputs before binding future identities, events and directions.
    This changes neither the objective nor the set of feasible matches. It cannot resolve
    a genuinely ambiguous physical slot. Count collisions separately in evaluation.
    """
    require(t.horizon == 0 and t.origin_ref is not None, "only H0 world coordinates")
    for f in ("allowed", "identifiable", "symmetry"):
        require(getattr(t, f, None) is None, "unsupported extra matching condition")
    x = t.origin_ref.values[:, :16]
    valid = t.origin_ref.valid[:, :16].all(-1)
    if t.com_ref is not None:
        x = torch.where(valid[..., None], x, t.com_ref.values[:, :16])
        valid = valid | t.com_ref.valid[:, :16].all(-1)
    x = x.masked_fill(~valid[..., None], float("inf"))
    order = torch.arange(16, device=x.device).expand(len(x), 16)
    row = torch.arange(len(x), device=x.device)[:, None]
    for k in (2, 1, 0):
        idx = x[row, order, k].argsort(dim=1, stable=True)
        order = order.gather(1, idx)
    same = (x[row, order[:, :-1]] == x[row, order[:, 1:]]).all(-1)
    require(
        not (same & valid[row, order[:, :-1]]).any(),
        "two indistinguishable H0 teacher origins",
    )
    order = torch.cat(
        [order, torch.arange(16, 19, device=x.device).expand(len(x), 3)], 1
    )
    reverse = order.argsort(1)

    def sorted_label(y):
        """Permute each H0 teacher and validity mask by the same deterministic position ordering."""
        if y is None:
            return None
        return replace(y, values=y.values[row, order], valid=y.valid[row, order])

    sorted_t = replace(
        t,
        origin_ref=sorted_label(t.origin_ref),
        com_ref=sorted_label(t.com_ref),
        rotation_ref_from_body=sorted_label(t.rotation_ref_from_body),
    )
    b = G0Adapter().bind_root(root, sorted_t)

    def restore(y):
        """Undo the teacher permutation after slot matching, preserving missing optional fields."""
        return None if y is None else y[row, reverse]

    reasons = (
        tuple(tuple(q[j] for j in ids) for q, ids in zip(b.reasons, reverse.tolist()))
        if b.reasons
        else ()
    )
    return replace(
        b,
        teacher_to_slot=restore(b.teacher_to_slot),
        matched=restore(b.matched),
        symmetry=restore(b.symmetry),
        anchor_indices=restore(b.anchor_indices),
        reasons=reasons,
    )
