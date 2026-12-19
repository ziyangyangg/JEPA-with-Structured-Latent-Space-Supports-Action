"""Opt-in runtime entity-attention fixes and entity decorrelation losses.

All patches are reversible and add no modules or checkpoint parameters.
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F


@contextmanager
def patch_dynamics_entity_attn(predictor, *, mode="none", inactive_bias=-6.0,
                               self_bias=0.0, exist_thresh=0.15):
    if mode not in ("none", "exist_soft", "exist_hard"):
        raise ValueError(f"unknown dynamics entity attention mode: {mode}")
    if mode == "none":
        yield predictor
        return
    geometry = predictor.geometry
    original = geometry.attention_bias

    def attention_bias(edge, c):
        bias = original(edge, c)
        p = c.existence_logits[:, :16].sigmoid().to(device=bias.device, dtype=bias.dtype)
        # Entity keys are the 16 environment rows at indices 8:24.
        key = torch.arange(8, 24, device=bias.device)
        if mode == "exist_soft":
            add = inactive_bias * (1.0 - p)
            bias = bias.clone()
            bias[:, :, :, 8:24] = bias[:, :, :, 8:24] + add[:, None, None, :]
        else:
            inactive = p < exist_thresh
            blocked = inactive[:, None, None, :].expand(-1, bias.shape[1], bias.shape[2], -1)
            # Body query k retains its own diagonal key even when that slot is absent.
            diag = torch.zeros((bias.shape[2], 16), dtype=torch.bool, device=bias.device)
            diag[8:24] = torch.eye(16, dtype=torch.bool, device=bias.device)
            blocked = blocked & ~diag[None, None]
            bias = bias.clone()
            part = bias[:, :, :, 8:24].masked_fill(blocked, -1e4)
            bias[:, :, :, 8:24] = part
        if self_bias:
            bias = bias.clone()
            idx = torch.arange(8, 27, device=bias.device)
            bias[:, :, idx, idx] += self_bias
        return bias

    with patch.object(geometry, "attention_bias", attention_bias):
        yield predictor


@contextmanager
def patch_joint_entity_attn(net, *, mode="none", exist_thresh=0.15,
                            keep_topk=0, future_scale=1.0, history_empty_mask=None):
    """Mask inactive entity rows in Joint context and predicted H2/H8 keys."""
    if mode not in ("none", "exist_mask"):
        raise ValueError(f"unknown joint entity attention mode: {mode}")
    if mode == "none":
        empty_rows = history_empty_mask
        if empty_rows is None:
            yield net
        else:
            original = net.context
            def context(root, language, history):
                x, keep = original(root, language, history)
                if history:
                    keep = keep.clone()
                    keep[:, :32] &= ~empty_rows[:, None]
                return x, keep
            with patch.object(net, "context", context):
                yield net
        return
    if keep_topk < 0:
        raise ValueError("keep_topk must be nonnegative")
    original_context = net.context
    active_box = {"value": None}

    def active_for(root):
        p = root.snapshot.fixed.existence_logits[:, :16].sigmoid()
        active = p >= exist_thresh
        need = max(1, int(keep_topk))
        ensure = (active.sum(1) == 0) | (keep_topk > 0)
        if ensure.any():
            top = p.topk(min(need, p.shape[1]), dim=1).indices
            fallback = torch.zeros_like(active).scatter_(1, top, True)
            active = torch.where(ensure[:, None], active | fallback, active)
        return active

    def context(root, language, history):
        active = active_for(root)
        x, keep = original_context(root, language, history)
        active_box.update(value=active, ctx_len=x.shape[1])
        keep = keep.clone()
        empty_rows = (history_empty_mask if history_empty_mask is not None
                      else getattr(net, "_history_empty_mask", None))
        if history and empty_rows is not None:
            keep[:, :32] &= ~empty_rows[:, None]
        roots = (*history, root)
        for i, r in enumerate(roots):
            p = r.snapshot.fixed.existence_logits[:, :16].sigmoid()
            local = p >= exist_thresh
            if keep_topk > 0 or (local.sum(1) == 0).any():
                top = p.topk(min(max(1, keep_topk), 16), dim=1).indices
                local = local | torch.zeros_like(local).scatter_(1, top, True)
            start = 32 * i + 8
            keep[:, start:start + 16] &= local
        return x, keep

    # The upstream Block builds an all-readable future mask internally. Intercept
    # MHA's padding mask outside the compiled physics blocks, at the Joint boundary.
    patches = [patch.object(net, "context", context)]
    try:
        with patches[0]:
            with _joint_future_mask(net, active_box, future_scale):
                yield net
    finally:
        active_box["value"] = None


@contextmanager
def _joint_future_mask(net, active_box, future_scale):
    contexts = []
    # Patch per-instance attention modules; the wrapper leaves all non-H2/H8
    # calls untouched and modifies only the 64 predicted future keys.
    for block in net.blocks:
        attn = block.attn
        original = attn.forward

        def wrapped(query, key, value, *args, _original=original, **kwargs):
            pad = kwargs.get("key_padding_mask")
            active = active_box["value"]
            if active is not None and pad is not None:
                extra_len = pad.shape[1] - active_box["ctx_len"] - query.shape[1]
                if extra_len == 64 and (~pad[:, -64:]).any():
                    inactive = torch.ones_like(active) if future_scale <= 0 else ~active
                    other = active.new_zeros((len(active), 8))
                    inactive_future = torch.cat((other, inactive, other), 1).repeat(1, 2)
                    new_pad = pad.clone()
                    new_pad[:, -64:] |= inactive_future
                    kwargs["key_padding_mask"] = new_pad
            return _original(query, key, value, *args, **kwargs)

        contexts.append(patch.object(attn, "forward", wrapped))
    with contexts[0] if len(contexts) == 1 else _patch_stack(contexts):
        yield


@contextmanager
def _patch_stack(items):
    with_items = []
    try:
        for item in items:
            item.__enter__(); with_items.append(item)
        yield
    finally:
        for item in reversed(with_items):
            item.__exit__(None, None, None)


def geometry_entity_decorr_loss(aux, root, *, overlap_w=0.0, mass_w=0.0,
                                target_entity_mass=0.25):
    """Return weighted overlap/mass penalties and their diagnostics."""
    ref = root.snapshot.fixed.existence_logits
    zero = ref.sum() * 0
    result = {"geometry_overlap": zero, "geometry_mass": zero}
    assignment = getattr(aux, "current_assignment", None)
    if assignment is None and isinstance(aux, dict):
        assignment = aux.get("current_assignment")
    if assignment is None:
        return result
    a = assignment[:, :16].float()
    weights = ref[:, :16].sigmoid().to(a)
    norm = F.normalize(a, dim=-1, eps=1e-8)
    sim = torch.einsum("bip,bjp->bij", norm, norm).clamp_min(0)
    pair = weights[:, :, None] * weights[:, None, :]
    eye = torch.eye(16, device=a.device, dtype=torch.bool)[None]
    pair = pair.masked_fill(eye, 0)
    overlap = (sim.square() * pair).sum() / pair.sum().clamp_min(1e-8)
    entity_mass = a.sum(1).sum(-1) / assignment.float().sum((1, 2)).clamp_min(1e-8)
    mass = F.relu(target_entity_mass - entity_mass).square().mean()
    result["geometry_overlap"] = overlap * overlap_w
    result["geometry_mass"] = mass * mass_w
    return result


def dynamics_entity_decorr_loss(rollout_states, existence_logits):
    """Weighted squared off-diagonal cosine similarity across entity body states."""
    existence = existence_logits[:, :16].sigmoid()
    losses = []
    for state in rollout_states:
        body = getattr(state, "body", None)
        if body is None and isinstance(state, dict):
            body = state.get("body")
        if body is None:
            continue
        x = body[:, :16].float()
        cosine = F.normalize(x, dim=-1, eps=1e-8) @ F.normalize(x, dim=-1, eps=1e-8).transpose(1, 2)
        weight = existence[:, :, None] * existence[:, None, :]
        eye = torch.eye(16, device=x.device, dtype=torch.bool)[None]
        weight = weight.masked_fill(eye, 0)
        count = (existence >= .15).sum(1)
        per = (cosine.square() * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1e-8)
        losses.append(per[count >= 2])
    if not losses or not any(x.numel() for x in losses):
        return existence_logits.sum() * 0
    return torch.cat([x for x in losses if x.numel()]).mean()
