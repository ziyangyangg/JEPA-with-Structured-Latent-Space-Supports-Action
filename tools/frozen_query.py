"""Within-checkpoint W->A read ablation. Fit-only, paired, no optimizer or action execution."""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from exwm_core.bridge.manifest import require, sha
from exwm_joint.compare import measure
from exwm_joint.fitpack import PortableFit
from exwm_joint.inference import Session


def without_future(net):
    """Share all weights in an evaluation-only view with W-to-A reading disabled. Preserve the second bit."""
    require(
        not net.training and net.cfg.variant == "main" and net.cfg.a_reads_w,
        "expected eval-mode main M10 or M11",
    )
    # Share the same immutable weights. Replace only this view's top-level configuration.
    view = copy.copy(net)
    view.cfg = replace(net.cfg, mode="M0" + net.cfg.mode[2])
    return view


@torch.no_grad()
def score(net, root, past, words, records):
    """Measure actual and masked action errors on identical observations and signed targets. Return keyed on/off metric pairs."""
    off = without_future(net)
    a, b = (measure(m.generate(root, words, past), records) for m in (net, off))
    require(a.keys() == b.keys(), "inconsistent supervision")
    result = {}
    for key, row in a.items():
        result[key] = {}
        for metric, on_value in row.items():
            if metric.startswith("goal_"):
                continue
            off_value = b[key][metric]
            require((on_value is None) == (off_value is None), "inconsistent support")
            if on_value is not None:
                result[key][metric] = [on_value, off_value]
            else:
                result[key][metric] = None
    return result


def summarize(rows):
    """Bootstrap paired differences across ancestors. Positive off-minus-on errors favor reading the predicted future."""
    report = {}
    for metric in next(iter(rows.values())):
        groups = defaultdict(list)
        for key, row in rows.items():
            if row[metric] is not None:
                groups[key[0]].append(row[metric])
        n = len(groups)
        if not n:
            report[metric] = None
            continue
        values = np.stack([np.mean(groups[k], axis=0) for k in sorted(groups)])
        delta = values[:, 1] - values[:, 0]
        ix = np.random.default_rng(71).integers(n, size=(2000, n))
        report[metric] = {
            "parents": n,
            "windows": sum(map(len, groups.values())),
            "on": float(values[:, 0].mean()),
            "off": float(values[:, 1].mean()),
            "off_minus_on": float(delta.mean()),
            "ci95": np.quantile(delta[ix].mean(1), [0.025, 0.975]).tolist()
            if n > 1
            else None,
        }
    return report


@torch.no_grad()
def main():
    """Load a main M10 or M11 checkpoint and compare its own two readout paths on a deterministic fit panel."""
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--world", type=Path)
    g.add_argument("--foundation", type=Path)
    p.add_argument("--text-dir", type=Path, required=True)
    p.add_argument("--fit-pack", type=Path, required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--per-parent", type=int, default=1)
    args = p.parse_args()
    require(args.per_parent >= 0, "invalid window count")
    f = PortableFit(args.fit_pack)
    s = Session.load(
        args.foundation or args.world,
        args.head,
        args.text_dir,
        args.device,
        foundation=bool(args.foundation),
    )
    require(s.meta["lag"] == 2, "history mismatch")
    mode = without_future(s.net).cfg.mode
    words = s.words([s.meta["instruction"]])
    result = {
        "scope": "fit diagnostic, frozen checkpoint, positive error delta favors reading W",
        "weights": sha(args.head),
        "world": s.meta["world"],
        "trained_mode": s.net.cfg.mode,
        "masked_mode_only_at_inference": mode,
        "per_parent": args.per_parent,
        "results": {},
    }
    for h in (2, 8):
        rng = np.random.default_rng(71)
        rows = {}
        for group in f.groups[h]:
            for k in rng.permutation(group)[: args.per_parent or len(group)]:
                root, past, r, _ = f.batch(s.world, h, np.array([k]), args.device)
                s.check_history(root, words, past)
                pair = score(s.net, root, past, words, r)
                require(rows.keys().isdisjoint(pair), "duplicate evaluation root")
                rows.update(pair)
        result["results"][h] = summarize(rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
