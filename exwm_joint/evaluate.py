"""Offline fixed-panel reader for fit diagnostics. Never imports or discovers a hidden fold."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from exwm_core.bridge.manifest import require
from exwm_core.model.instruction import FrozenText

from .checkpoint import load_joint, load_world, read
from .compare import measure, summarize, validate_comparison
from .fitpack import PortableFit
from .foundation import load_foundation
from .loss import signed_targets
from .task import TASK, encode_task, verify_text
from .train import text_digest


@torch.no_grad()
def physical_metrics(world, record, teacher):
    """Measure one physical root. Report position, displacement, visual and contact errors versus static, velocity and copy baselines."""
    h = world.H
    pred = world.rollout
    for j, keys in enumerate(record.keys, 1):
        pred.check_keys(j, keys)
    y = signed_targets(world.root, record)
    pos = y.boundary.position
    p = pos.values[0, 0, :, :16]
    valid = pos.valid[0, 0, :, :16].all(-1).all(0)
    require(valid.sum() == 5, "missing D293 objects")
    z = torch.stack([s.physical.origin_ref[0, :16] for s in pred.states])

    def mm(value):
        """Average Euclidean object-origin errors over valid slots and time, converting metres to millimetres."""
        return float(value[..., valid, :].norm(dim=-1).mean() * 1000)

    drift = z[1:] - z[:1]
    actual = p[1:] - p[:1]
    truth = teacher[h]
    require(truth.keys == record.keys[-1], "visual endpoint mismatch")

    def mse(x):
        """Return the scalar squared distance per feature to the masked endpoint visual teacher."""
        return float((x - truth.values).square().mean())

    vel = world.root.state.velocity_ref[0, :16]
    t = torch.arange(1, h + 1, device=z.device)[:, None, None] * 0.05
    e = y.events.global_events
    score = torch.stack([c.global_events.sigmoid()[0] for c in world.events])
    brier = (score - e.values[0, 0].float()).square()[e.valid[0, 0]].mean()
    return {
        "h0_mm": mm(z[0] - p[0]),
        "fde_mm": mm(z[-1] - p[-1]),
        "copy_fde_mm": mm(z[0] - p[-1]),
        "delta_ade_mm": mm(drift - actual),
        "zero_ade_mm": mm(actual),
        "constant_velocity_ade_mm": mm(t * vel - actual),
        "visual_mse": mse(world.latent(h)[:, 0, :8]),
        "copy_visual_mse": mse(world.latent(0)[:, 0, :8]),
        "event_brier": float(brier),
    }


def average(rows):
    """Average each available metric within ancestor first, then average ancestors equally. Return counts as well as means."""
    by_parent = {}
    for k, row in rows.items():
        by_parent.setdefault(k[0], []).append(row)
    means = {}
    for name in next(iter(rows.values())):
        sample = [
            [r[name] for r in rr if r[name] is not None] for rr in by_parent.values()
        ]
        x = [np.mean(a) for a in sample if a]
        means[name] = {"parents": len(x), "mean": float(np.mean(x)) if x else None}
    return means


@torch.no_grad()
def main():
    """Evaluate zero, one or four heads on a deterministic fit panel. Write a single JSON report to standard output."""
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--world", type=Path)
    g.add_argument("--foundation", type=Path)
    p.add_argument("--fit-pack", type=Path, required=True)
    p.add_argument("--head", type=Path, action="append", default=[])
    p.add_argument("--text-dir", type=Path)
    p.add_argument(
        "--per-parent", type=int, default=1, help="0 uses every eligible window"
    )
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    require(
        len(a.head) in (0, 1, 4) and a.per_parent >= 0, "pass zero, one or four heads"
    )
    f = PortableFit(a.fit_pack)
    world, digest = (
        load_world(a.world, a.device, f.bank)
        if a.world
        else load_foundation(a.foundation, a.device, f.bank)
    )
    from .code import World

    heads = {}
    meta = {}
    if a.head:
        require(a.text_dir, "need the pinned language assets")
        verify_text(a.text_dir)
        lang = encode_task(FrozenText.from_local(a.text_dir), [TASK["instruction"]])
        from dataclasses import replace

        words = replace(
            lang, values=lang.values.float().to(a.device), valid=lang.valid.to(a.device)
        )
        for path in a.head:
            net, exp = load_joint(world.predictor, digest, path)
            require(
                exp["lag"] == 2
                and text_digest(words) == exp["embedding"]
                and net.cfg.mode not in heads,
                "head mismatch",
            )
            heads[net.cfg.mode] = net
            meta[net.cfg.mode] = (exp, read(path)[0]["step"])
        if len(heads) == 4:
            validate_comparison(meta)
    result = {
        "scope": "fit_diagnostic_only",
        "world": digest,
        "per_parent": a.per_parent,
        "seed_for_selection": 71,
        "results": {},
    }
    for h in (2, 8):
        rng = np.random.default_rng(71)
        selected = np.concatenate(
            [rng.permutation(g)[: a.per_parent or len(g)] for g in f.groups[h]]
        )
        logs = {k: {} for k in heads}
        actual = {}
        for i in selected:
            root, past, r, future = f.batch(
                world, h, np.array([i]), a.device, with_history=bool(heads)
            )
            key = (r.observed[0].parent, r.observed[0].root)
            require(key not in actual, "duplicate root")
            phys = World.from_rollout(world.predictor(root, r.query, emit_code=True))
            actual[key] = physical_metrics(phys, r, future)
            for name, net in heads.items():
                row = measure(net.generate(root, words, past), r)
                require(not set(logs[name]).intersection(row), "duplicate score")
                logs[name].update(row)
        result["results"][h] = {
            "roots": len(actual),
            "physical": average(actual),
            "policy": summarize(logs)
            if len(heads) == 4
            else {k: average(v) for k, v in logs.items()},
        }
    result["heads"] = {
        k: {"variant": v[0]["config"]["variant"], "seed": v[0]["seed"], "step": v[1]}
        for k, v in meta.items()
    }
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
