"""Read-only entity slot diagnostics on paired LIBERO H8 replay windows.

Stage 1 needs the same pinned local DINO/Wan assets as online geometry training
(EXWM_TRANSFER / EXWM_VAE). Stages 2 and 3 use the geometry root cache. Use
python -B -m to also suppress Python's bytecode cache on a fresh checkout.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import atomic_write_json, sha256_file
from .cache import cached_batch
from .dataset import LiberoDataset, records_to
from .eval_fast import _check_head
from .train_fast import (
    MODES, TaskTable, _cached_predictor, _configure_precision, _install_head,
    _load, _make_joint, _root_bank, _set_center, _world, _world_state,
)

ENTITY = slice(8, 24)
FEATURES = {"content_78": slice(18, 96), "origin_3": slice(0, 3), "latent_96": slice(None)}
DYNAMICS_STEPS = (1, 2, 8)
ENDPOINTS = (0, 2, 8)
EPS_M = 0.02


class Metrics:
    """Pool observations before taking quantiles; keep undefined values as null."""

    def __init__(self):
        self.values = defaultdict(list)

    def add(self, key, x):
        self.values[key].append(x.detach().reshape(-1).cpu().numpy())

    def report(self):
        tree = {}
        for key, chunks in self.values.items():
            x = np.concatenate(chunks)
            if not np.isfinite(x).all():
                raise FloatingPointError(f"nonfinite metric: {'.'.join(key)}")
            stats = dict(count=int(x.size), mean=None, median=None, p90=None, max=None)
            if x.size:
                median, p90 = np.quantile(x, [0.5, 0.9])
                stats.update(mean=float(x.mean(dtype=np.float64)), median=float(median),
                             p90=float(p90), max=float(x.max()))
            branch = tree
            for item in key[:-1]:
                branch = branch.setdefault(item, {})
            branch[key[-1]] = stats
        return tree


def _active(root):
    return root.snapshot.fixed.existence_logits[:, :16].sigmoid() > 0.5


def _pairs(mask):
    return (mask[:, :, None] & mask[:, None, :]).triu(diagonal=1)


def _cosine(x):
    unit = F.normalize(x, dim=-1)
    return (unit @ unit.transpose(1, 2)).clamp(-1, 1)


def _spread(metrics, path, x, mask):
    metrics.add((*path, "cosine"), _cosine(x)[_pairs(mask)])
    # Center within each sample and each slot subset. XX^T has the same
    # nonzero eigenvalues as X^T X, and covariance scaling cancels in the ratio.
    count = mask.sum(1)
    x = x.double().masked_fill(~mask[..., None], 0)
    x = (x - x.sum(1, keepdim=True) / count.clamp_min(1)[:, None, None])
    x = x.masked_fill(~mask[..., None], 0)
    gram = x @ x.transpose(1, 2)
    trace = gram.diagonal(dim1=1, dim2=2).sum(1)
    denom = gram.square().sum((1, 2))
    take = (count >= 2) & (denom > 0)
    metrics.add((*path, "effective_rank_centered"), trace[take].square() / denom[take])
    metrics.add((*path, "zero_variance_rate"), (denom[count >= 2] == 0).float())


def _latent_spread(metrics, path, z, mask):
    for name, features in FEATURES.items():
        _spread(metrics, (*path, name), z[..., features], mask)


def _matching(root, records):
    from exwm_core.bridge.binding import bind

    target = records.h0()
    binding = bind(root, target)
    ids = binding.teacher_to_slot[:, :16]
    matched = binding.matched[:, :16]
    mask = (F.one_hot(ids.clamp_min(0), 16).bool() & matched[..., None]).any(1)
    return ids, mask


def _positions(metrics, path, pred, mask, gt, gt_valid):
    # Direct subtraction avoids cdist cancellation for nearly coincident slots.
    dist = (pred[:, :, None] - pred[:, None, :]).norm(dim=-1)
    metrics.add((*path, "pred_pair_distance_cm"), dist[_pairs(mask)] * 100)
    gt_to_slots = (gt[:, :, None] - pred[:, None, :]).norm(dim=-1)
    nearest = gt_to_slots.masked_fill(~mask[:, None, :], torch.inf).argmin(-1)
    # No eligible predictions means undefined, even if there are GT pairs.
    pair = _pairs(gt_valid & mask.any(1, keepdim=True))
    rows = torch.arange(len(pred), device=pred.device)[:, None, None]
    a, b = nearest[:, :, None], nearest[:, None, :]
    same, close = a == b, dist[rows, a, b] < EPS_M
    for name, event in (("same_slot", same), ("distinct_slots_within_2cm", close & ~same),
                        ("same_or_within_2cm", same | close)):
        metrics.add((*path, "nearest_gt_collision", name), event[pair].float())


def _geometry_batch(world, ds, rows, device, metrics):
    from exwm_core.bridge.routes import observed

    # Same H0 path as LiberoDataset.batch(..., with_history=False), without
    # encoding the unused H2/H8 visual teachers. Chain.encode requests aux.
    records = records_to(ds.records(8, rows), device)
    window = ds.bank.window(ds.windows["root_frame_idx"][rows], device)
    saved = {}
    formation = world.formation
    with ExitStack() as stack:
        for handle in (
            formation.mix.register_forward_pre_hook(
                lambda m, args: saved.update(mix_args=args)),
            formation.mix.layers[0].register_forward_pre_hook(
                lambda m, args: saved.update(mix_input=args[0])),
            formation.mix.register_forward_hook(
                lambda m, args, out: saved.update(mix_output=out)),
            formation.filter_episode.correct.register_forward_pre_hook(
                lambda m, args: saved.update(grid_valid=args[1].tokens.valid)),
        ):
            stack.callback(handle.remove)
        value, root, _ = observed(world, window, records.observed, decode=False)
    root = ds.bank.calibrate(root)

    probs = root.snapshot.fixed.existence_logits[:, :16].sigmoid()
    active = probs > 0.5
    ids, matched = _matching(root, records)
    count05, count02 = active.sum(1), (probs > 0.2).sum(1)
    for name, x in (("probability", probs), ("count_p_gt_05", count05),
                    ("count_p_gt_02", count02), ("matched_count", matched.sum(1))):
        metrics.add(("existence", name), x)

    a = value.aux.current_assignment[:, :20]
    valid = saved["grid_valid"]
    if a.shape != (len(rows), 20, valid.shape[1]):
        raise RuntimeError("unexpected SlotCorrector assignment/grid shape")
    cell = a.transpose(1, 2)[valid]
    entropy = -torch.special.xlogy(cell, cell).sum(1)
    for name, x in (("entropy_nats", entropy), ("effective_slots", entropy.exp()),
                    ("top1_mass", cell.amax(1)), ("entity_mass", cell[:, :16].sum(1)),
                    ("robot_parts_mass", cell[:, 16:19].sum(1)), ("background_mass", cell[:, 19])):
        metrics.add(("assignment", name), x)
    maps = a[:, :16].masked_fill(~valid[:, None], 0)
    overlap_pairs = _pairs(active & (maps.norm(dim=-1) > 0))
    metrics.add(("assignment", "active_map_cosine"), _cosine(maps)[overlap_pairs])

    _, mix_root, conditions = saved["mix_args"]
    # Hidden coordinates have no physical/content slices. Apply the same
    # trained projector on both sides of the mixer for an aligned comparison.
    unmixed = formation.project(saved["mix_input"], mix_root, conditions=conditions,
                                reference_frame=root.latent.reference_frame,
                                interface=root.latent.interface).values
    z = root.latent.values[:, ENTITY]
    label = records.boundary.position
    gt, gt_valid = label.values[:, 0, 0, :16], label.valid[:, 0, 0, :16].all(-1)
    gt_dist = (gt[:, :, None] - gt[:, None, :]).norm(dim=-1)
    metrics.add(("geometry", "gt_pair_distance_cm"), gt_dist[_pairs(gt_valid)] * 100)
    for name, mask in (("all", torch.ones_like(active)), ("active", active), ("matched", matched)):
        for where, hidden in (("mixer_input_hidden", saved["mix_input"]),
                              ("mixer_output_hidden", saved["mix_output"])):
            _spread(metrics, ("representations", name, where), hidden[:, ENTITY], mask)
        for where, latent in (("mixer_input_projected", unmixed[:, ENTITY]),
                              ("mixer_output_projected", value.latent.values[:, ENTITY]),
                              ("step_root", z)):
            _latent_spread(metrics, ("representations", name, where), latent, mask)
        _positions(metrics, ("geometry", name), z[..., :3], mask, gt, gt_valid)

    probs, count05, count02, ids = (x.cpu().tolist() for x in (probs, count05, count02, ids))
    return [
        {"window_row": int(row), "probabilities": p, "count_p_gt_05": n05, "count_p_gt_02": n02,
         "teacher_to_slot": mapping, "matched_slot_indices": sorted(j for j in mapping if j >= 0)}
        for row, p, n05, n02, mapping in zip(rows, probs, count05, count02, ids, strict=True)
    ]


def _action_weights(original, block, records, dynamic, memory, affine, bias):
    # Replay only the logits with the exact ActionBlock operation order, and
    # leave the original attention output and residual path in charge.
    step = len(records) + 1
    weights = None
    if step in DYNAMICS_STEPS:
        shift, scale = affine.chunk(6, -1)[:2]
        t = (1 + scale) * block.norm(dynamic) + shift
        src = torch.cat((t, block.norm(memory)), 1)
        key, _ = block.key_value(src).chunk(2, -1)
        q, k = (x.unflatten(-1, (block.heads, -1)).transpose(1, 2) for x in (block.query(t), key))
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        weights = (logits if bias is None else logits + bias).softmax(-1)
    records.append(weights)
    return original(dynamic, memory, affine, bias)


def _key_groups(weights, active, start=0):
    """Group labels for one 32-token block of attention keys."""
    key = torch.arange(weights.shape[-1], device=weights.device) - start
    entity_mass = torch.zeros((len(active), len(key)), device=key.device, dtype=torch.bool)
    entity_mass[:, start + 8:start + 24] = active
    return {
        "visual": (key >= 0) & (key < 8),
        "active_entity": entity_mass,
        "inactive_entity": (key >= 8) & (key < 24) & ~entity_mass,
        "robot": (key >= 24) & (key < 28),
        "context": (key >= 28) & (key < 32),
    }


def _mass(metrics, path, weights, groups, query_mask=None):
    # [B,H,Q,K] or [B,Q,K]; masks may be key-only or sample-dependent.
    names = tuple(groups)
    masks = torch.stack([groups[name].expand(weights.shape[0], -1) for name in names], -1)
    w = weights.reshape(len(weights), -1, weights.shape[-1])
    mass = w @ masks.to(w.dtype)
    if query_mask is not None:
        mass = mass[query_mask.expand(len(w), -1)]
    for ix, name in enumerate(names):
        metrics.add((*path, name), mass[..., ix])


def _dynamics_attention(metrics, captured, active):
    for layer, by_step in enumerate(captured):
        if len(by_step) != 8:
            raise RuntimeError(f"ActionBlock {layer} did not run eight times")
        for step in DYNAMICS_STEPS:
            weights = by_step[step - 1]
            if weights.shape != (len(active), 6, 28, 32):
                raise RuntimeError(f"unexpected ActionBlock attention shape: {weights.shape}")
            groups = _key_groups(weights, active)
            groups["other_active_entity"] = groups.pop("active_entity")
            for name, ids, choose in (
                ("active_entity", slice(8, 24), active[:, None, :].expand(-1, 6, -1).flatten(1)),
                ("hand_query_24_26", slice(24, 27), None),
            ):
                w = weights[:, :, ids].clone()
                q = torch.arange(28, device=w.device)[ids]
                self_mass = w.gather(-1, q[None, None, :, None].expand(*w.shape[:-1], 1))
                w.scatter_(-1, q[None, None, :, None].expand_as(self_mass), 0)
                path = ("attention", f"H{step}", f"layer_{layer}", name)
                self_mass = self_mass.reshape(len(w), -1)
                metrics.add((*path, "self_slot"), self_mass if choose is None else self_mass[choose])
                _mass(metrics, path, w, groups, choose)


def _commanded_rollout(predictor, root, records, active, metrics):
    captured = [[] for _ in predictor.blocks]
    with ExitStack() as stack:
        for block, calls in zip(predictor.blocks, captured, strict=True):
            wrapped = partial(_action_weights, block.apply_modulation, block, calls)
            stack.enter_context(patch.object(block, "apply_modulation", wrapped))
        rollout = predictor(root, records.query)
    _dynamics_attention(metrics, captured, active)
    for h in ENDPOINTS:
        tag = f"H{h}"
        _latent_spread(metrics, ("rollout", tag), rollout.latent(h)[:, 0, ENTITY], active)
        pos = records.boundary.position
        gt, valid = pos.values[:, 0, h, :16], pos.valid[:, 0, h, :16].all(-1)
        _spread(metrics, ("gt_origin_3", tag), gt, valid)
        distance = (gt[:, :, None] - gt[:, None, :]).norm(dim=-1)
        metrics.add(("gt_pair_distance_cm", tag), distance[_pairs(valid)] * 100)
    return rollout


def _finite_difference(predictor, root, query, nominal, active, matched, rows):
    # In pass j each eligible sample perturbs its own slot j independently;
    # there is no batch/candidate mixing in the native predictor.
    pos = root.state.origin_ref
    base = nominal.states[8]
    b = len(pos)
    jac = pos.new_full((b, 16, 16, 2), float("nan"))
    for j in matched.any(0).nonzero(as_tuple=True)[0].tolist():
        offset = torch.zeros_like(pos)
        offset[:, j, 0] = EPS_M * matched[:, j]
        changed = replace(root, state=replace(root.state, origin_ref=pos + offset))
        state = predictor(changed, query).states[8]
        dp = (state.physical.origin_ref[:, :16] - base.physical.origin_ref[:, :16]).norm(dim=-1)
        dz = (state.body[:, :16] - base.body[:, :16]).norm(dim=-1)
        jac[:, :, j] = torch.stack((dp, dz), -1) / EPS_M
    eye = torch.eye(16, dtype=torch.bool, device=pos.device)[None]
    diagonal = eye & matched[:, None, :]
    offdiag = ~eye & active[:, :, None] & matched[:, None, :]
    jac, diagonal, offdiag, active, matched = (
        x.cpu().numpy() for x in (jac, diagonal, offdiag, active, matched)
    )
    result = {"epsilon_m": EPS_M, "axis": "x", "window_rows": rows.tolist(),
              "active_output_slots": [np.flatnonzero(m).tolist() for m in active],
              "matched_input_slots": [np.flatnonzero(m).tolist() for m in matched]}
    for ix, name in enumerate(("position", "body")):
        x = jac[..., ix]
        d, o = x[diagonal], x[offdiag]
        if not (np.isfinite(d).all() and np.isfinite(o).all()
                and np.isfinite(x[np.broadcast_to(matched[:, None, :], x.shape)]).all()):
            raise FloatingPointError(f"nonfinite finite difference: {name}")
        d_mean = float(d.mean(dtype=np.float64)) if d.size else None
        o_mean = float(o.mean(dtype=np.float64)) if o.size else None
        result[name] = {"diag_mean": d_mean, "diag_count": int(d.size),
                        "offdiag_mean": o_mean, "offdiag_count": int(o.size),
                        "offdiag_over_diag": o_mean / d_mean if d_mean and o_mean is not None else None,
                        "matrix_by_sample": np.where(np.isfinite(x), x.astype(object), None).tolist()}
    return result


def _joint_weights(original, captured, *args, **kwargs):
    output, _ = original(*args, **kwargs)
    measured = {**kwargs, "need_weights": True, "average_attn_weights": True}
    _, weights = original(*args, **measured)
    captured.append(weights)
    # Keep native need_weights=False outputs to preserve the nominal proposal.
    return output, None


def _joint_batch(net, root, history, language, active, metrics):
    captured = [[] for _ in net.blocks]
    with ExitStack() as stack:
        for block, calls in zip(net.blocks, captured, strict=True):
            stack.enter_context(patch.object(block.attn, "forward",
                                            partial(_joint_weights, block.attn.forward, calls)))
        proposal = net(root, language=language, history=history).proposal
    loops = 1 if net.cfg.variant == "one_round" else net.cfg.rounds
    # Per layer the native order is A_initial, W_1, A_1, ..., W_final, A_final.
    root_masks = [*map(_active, history), active]
    text_start = 32 * len(root_masks)
    ctx_end = text_start + language.values.shape[1]
    for layer, calls in enumerate(captured):
        if len(calls) != 1 + 2 * loops:
            raise RuntimeError(f"unexpected Joint layer {layer} call count: {len(calls)}")
        selected = [(f"world_round_{r}", calls[2 * r - 1], False) for r in range(1, loops + 1)]
        selected.append(("action_final", calls[-1], True))
        for name, weights, is_action in selected:
            q_count = net.cfg.horizon if is_action else 8
            z_end = ctx_end + q_count
            k = torch.arange(weights.shape[-1], device=weights.device)
            future_size = (16 if net.cfg.variant == "visual_query_only" else 64) if is_action else 8
            if weights.shape != (len(active), q_count, z_end + future_size):
                raise RuntimeError(f"unexpected Joint {name} attention shape: {weights.shape}")
            ctx = {}
            for t, mask in enumerate(root_masks):
                for group, select in _key_groups(weights, mask, 32 * t).items():
                    ctx[group] = ctx.get(group, False) | select
            groups = {f"ctx_{group}": select for group, select in ctx.items()}
            groups["ctx_text"] = (k >= text_start) & (k < ctx_end)
            groups["query_memory"] = (k >= ctx_end) & (k < z_end)
            if is_action and net.cfg.a_reads_w:
                if future_size == 16:
                    for group in ctx:
                        groups[f"future_{group}"] = (k >= z_end) if group == "visual" else k < 0
                else:
                    h2, h8 = (_key_groups(weights, active, z_end + t) for t in (0, 32))
                    groups.update({f"future_{g}": h2[g] | h8[g] for g in h2})
            else:
                # World queries have self-generated actions after query memory.
                # Final A in M0x gets a masked future segment; its mass is zero.
                groups["masked_future" if is_action else "own_action"] = k >= z_end
            _mass(metrics, ("attention", name, f"layer_{layer}"), weights, groups)
    for h in ENDPOINTS:
        _latent_spread(metrics, ("proposal_goal", f"H{h}"), proposal.goal.latent(h)[:, 0, ENTITY], active)


def _head_models(paths, ds, device, word_table, world, dynamics_blob, dyn_sha, cache_sha):
    dyn_state = _world_state(dynamics_blob)
    for mode, path in paths.items():
        blob = _load(path)
        meta = blob["meta"]
        _check_head(ds, blob, word_table, dyn_sha, dyn_state,
                    cache_sha if meta.get("root_cache_sha256") is not None else None)
        variant = blob["config"].get("variant", "main")
        net = _make_joint(world, ds, device, mode, word_table, meta["seed"], variant)
        _install_head(net, blob)
        _set_center(net.physics, ds)
        yield mode, net.eval().requires_grad_(False), {
            "path": str(path), "step": blob["step"], "variant": variant,
            "a_reads_w": net.cfg.a_reads_w, "w_reads_a": net.cfg.w_reads_a,
        }


def _print_summary(result):
    def row(label, *stats):
        nums = ["--" if v is None else f"{v:.4f}" for v in stats]
        print(f"{label:<47} " + " ".join(f"{v:>10}" for v in nums))

    geom, dyn = result["stage1"], result["stage2"]
    print("\nStage 1                                           mean       p90")
    for name in ("count_p_gt_05", "count_p_gt_02", "matched_count"):
        s = geom["existence"][name]
        row(name, s["mean"], s["p90"])
    for name, s in geom["assignment"].items():
        row(name, s["mean"], s["p90"])
    for group, data in geom["geometry"].items():
        if group == "gt_pair_distance_cm":
            row("GT pair distance (cm)", data["mean"], data["p90"])
        else:
            s = data["pred_pair_distance_cm"]
            row(f"{group} pair distance (cm)", s["mean"], s["p90"])
            row(f"{group} nearest collision rate", data["nearest_gt_collision"]["same_or_within_2cm"]["mean"])

    print("\nRepresentation                                   content cos/rank       origin cos/rank         full cos/rank")

    def spread_row(label, data):
        row(label, *(data[part][metric]["mean"]
                     for part in FEATURES for metric in ("cosine", "effective_rank_centered")))

    for group, views in geom["representations"].items():
        for view in ("mixer_input_projected", "mixer_output_projected", "step_root"):
            spread_row(f"{group} {view}", views[view])

    def rollout(label, endpoints):
        for h, features in endpoints.items():
            spread_row(f"{label} {h}", features)

    rollout("Dynamics (issued commands)", dyn["rollout"])
    for h, data in dyn["gt_origin_3"].items():
        row(f"Measured GT {h}", None, None, data["cosine"]["mean"],
            data["effective_rank_centered"]["mean"], None, None)
    for mode, report in result.get("stage3", {}).items():
        for label in ("with_history", "cold_start"):
            rollout(f"{mode} {label}", report[label]["proposal_goal"])

    print("\nDynamics attention mass                              self     active   inactive     visual      robot    context")
    for h, layers in dyn["attention"].items():
        for layer, queries in layers.items():
            for name in ("active_entity", "hand_query_24_26"):
                s = queries[name]
                row(f"{h} {layer} {name}", *(s[g]["mean"] for g in (
                    "self_slot", "other_active_entity", "inactive_entity", "visual", "robot", "context",
                )))
    joint = result.get("stage3", {})
    if joint:
        print("\nJoint attention mass (final round and layer)       query     active   inactive     visual      robot    context       text      extra")
    groups = ("active_entity", "inactive_entity", "visual", "robot", "context")
    for mode, report in joint.items():
        for label in ("with_history", "cold_start"):
            queries = report[label]["attention"]
            finals = ("action_final", f"world_round_{len(queries) - 1}")
            for name in finals:
                s = queries[name][f"layer_{len(queries[name]) - 1}"]
                row(f"{mode} {label} {name}", s["query_memory"]["mean"],
                    *(s[f"ctx_{g}"]["mean"] for g in groups), s["ctx_text"]["mean"],
                    s.get("own_action", s.get("masked_future", {})).get("mean"))
                if "future_active_entity" in s:
                    row("  future mass", None, *(s[f"future_{g}"]["mean"] for g in groups))
    print("\nFinite difference H8                                diag    offdiag      ratio")
    for name in ("position", "body"):
        s = dyn["finite_difference"][name]
        row(name, s["diag_mean"], s["offdiag_mean"], s["offdiag_over_diag"])


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "root-cache", "geometry", "dynamics", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--text-dir", type=Path)
    parser.add_argument("--heads", nargs="+", default=[], metavar="MODE=PATH")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args(argv)
    if min(args.num_batches, args.batch_size) <= 0 or args.seed < 0:
        parser.error("batch counts and size must be positive and seed must be non-negative")
    paths = {}
    for arg in args.heads:
        mode, sep, path = arg.partition("=")
        if mode not in MODES or not sep or not path or mode in paths:
            parser.error(f"expected a unique MODE=PATH, got {arg!r}")
        paths[mode] = Path(path)
    if paths and args.text_dir is None:
        parser.error("--text-dir is required with --heads")
    repo = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    protected = (repo / "exwm_core", repo / "exwm_joint", args.dataset, args.root_cache, args.text_dir)
    if (args.out.suffix.lower() != ".json" or out.suffix.lower() != ".json"
            or any(out.is_relative_to(p.resolve()) for p in protected if p is not None)
            or out in {p.resolve() for p in (args.geometry, args.dynamics, *paths.values())}):
        parser.error("--out must be a JSON path outside input directories and upstream packages")
    return args, paths


@torch.no_grad()
def main(argv=None):
    args, paths = _parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    _configure_precision("fp32")
    print(f"Reading {args.split} replay manifest and checking files", file=sys.stderr)
    ds = LiberoDataset(args.dataset, split=args.split, lag=2)
    n = args.num_batches * args.batch_size
    if len(ds.pools[8]) < n:
        raise ValueError(f"H8 {args.split} has {len(ds.pools[8])} windows; requested {n} without replacement")
    batches = np.random.default_rng(args.seed).choice(ds.pools[8], n, replace=False)
    batches = batches.reshape(args.num_batches, args.batch_size)

    geometry = _load(args.geometry)
    dynamics = _load(args.dynamics)
    frozen = _world_state(geometry)
    for name, value in _world_state(dynamics).items():
        if not name.startswith("predictor.") and (name not in frozen or not torch.equal(frozen[name], value)):
            raise ValueError(f"dynamics checkpoint changed frozen geometry tensor: {name}")
    del frozen

    print(f"Stage 1: online geometry on {n} H8 windows", file=sys.stderr)
    world = _world(ds, device, blob=geometry)
    del geometry
    m1, per_root = Metrics(), []
    for rows in batches:
        per_root.extend(_geometry_batch(world, ds, rows, device, m1))
    del world
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("Stage 2: cached H0, issued commands and first-batch finite differences", file=sys.stderr)
    bank = _root_bank(ds, device, args.root_cache, geometry=args.geometry, dynamics_blob=dynamics)
    world = _cached_predictor(ds, device, args.dynamics, blob=dynamics)
    dyn_sha = sha256_file(args.dynamics)
    result = {
        "schema_version": 1, "split": args.split, "lag": ds.lag, "seed": args.seed,
        "device": str(device), "precision": "fp32", "batch_rows": batches.tolist(),
        "dataset_manifest_sha256": bank.manifest["dataset_manifest_sha256"],
        "workspace_center_m": ds.center.tolist(),
        "geometry_sha256": bank.manifest["geometry_ckpt_sha256"],
        "root_cache_sha256": bank.manifest["roots_sha256"], "dynamics_sha256": dyn_sha,
        "definitions": {
            "activity": "H0 existence p>0.5, fixed across rollout and future tokens; past context uses its own H0 probabilities",
            "cosine": "pooled unordered within-sample slot pairs; zero vectors normalized to zero",
            "effective_rank": "per-root participation ratio after centering within the slot subset; undefined for fewer than two slots or zero variance",
            "geometry": "GT distances use all labelled H0 objects; collision denominator is GT object pairs in roots with at least one eligible predicted slot",
            "mixer": "192-D hidden states plus the same trained structured projector before and after mixing; physical fields come from the EpisodeState",
            "dynamics": "native predictor with actual recorded commands (GT actions); measured GT origin metrics are separate and GT has no learned content",
            "attention": "mean mass across eligible query rows and heads (head-averaged for Joint); self removed from its key group in Stage 2",
            "hand_query_24_26": "Predictor TokenProjection order: palm, left finger, right finger; controller is 27. Canonical Z and Joint context instead put the controller at 24.",
            "finite_difference": "J[sample][output_slot_i][input_slot_j]; perturb matched input slots, summarize all matched diagonals and other active outputs",
        },
        "stage1": {**m1.report(), "per_root": per_root},
    }
    m2 = Metrics()
    fd = None
    for rows in batches:
        root, _, records, _ = cached_batch(bank, ds, 8, rows, with_history=False)
        active = _active(root)
        rollout = _commanded_rollout(world.predictor, root, records, active, m2)
        if fd is None:
            _, matched = _matching(root, records)
            fd = _finite_difference(world.predictor, root, records.query, rollout, active, matched, rows)
    result["stage2"] = {**m2.report(), "finite_difference": fd}

    if paths:
        words = TaskTable(ds, args.text_dir, device)
        result["stage3"] = {}
        for mode, net, info in _head_models(paths, ds, device, words, world, dynamics, dyn_sha,
                                             bank.manifest["roots_sha256"]):
            print(f"Stage 3: {mode}, with history and cold start", file=sys.stderr)
            mh, mc = Metrics(), Metrics()
            for rows in batches:
                root, history, _, _ = cached_batch(bank, ds, 8, rows, with_history=True)
                active, language = _active(root), words.gather(ds, rows)
                _joint_batch(net, root, history, language, active, mh)
                _joint_batch(net, root, (), language, active, mc)
            result["stage3"][mode] = {"checkpoint": info, "with_history": mh.report(),
                                      "cold_start": mc.report()}
    json.dumps(result, allow_nan=False)
    atomic_write_json(args.out, result)
    _print_summary(result)
    print(f"\nJSON: {args.out}")


if __name__ == "__main__":
    main()

