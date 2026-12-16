"""Paired D293 offline comparison. Caller supplies an approved split and predictions.
No reads, split discovery, actuation, rankings or automatic job starts.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from exwm_core.bridge.manifest import require

from .loss import signed_targets
from .model import MODES


def validate_comparison(metadata):
    """Require the same model parent, exposure plan, language, head design and step."""
    ref = None
    require(set(metadata) == set(MODES), "need four checkpoints")
    for name, (meta, step) in metadata.items():
        cfg = meta["config"]
        require(
            name == cfg["mode"] and step > 0 and meta["steps"] >= step,
            "wrong experiment tag",
        )
        identity = (
            {**meta, "config": {k: v for k, v in cfg.items() if k != "mode"}},
            step,
        )
        if ref is None:
            ref = identity
        require(identity == ref, "unpaired checkpoint or exposure plan")


@torch.no_grad()
def measure(proposal, records):
    """One observation per root and horizon. Only verified masks enter metrics."""
    world = proposal.goal
    root = world.root
    y = signed_targets(root, records)
    u = records.query.u[:, 0]
    h = u.shape[1]
    a = proposal.commands[:, :h]
    arm = (a[:, :, :3] - u[:, :, :3]).norm(dim=-1)
    jaw = (a[..., 6] != u[..., 6]).float()
    before = root.state.controller[:, 37:38]
    valid = root.state.controller_observed[:, 37:38]
    previous = torch.cat((before, u[:, :-1, 6]), 1)
    switch = (previous != u[..., 6]) & torch.cat(
        (valid, torch.ones_like(jaw[:, 1:], dtype=torch.bool)), 1
    )
    label = y.boundary.position
    ref = label.values[:, 0, :, :16]
    known = label.valid[:, 0, :, :16].all(-1)
    pred = torch.stack(
        [s.physical.origin_ref[:, :16] for s in world.states[: h + 1]], 1
    )
    require(not y.boundary.position_is_com.any(), "D293 origin metrics only")
    d = ((pred[:, 1:] - pred[:, :1]) - (ref[:, 1:] - ref[:, :1])).norm(dim=-1) * 1000
    ok = known[:, 1:] & known[:, :1]
    event = y.events.global_events
    brier = (
        torch.stack([e.global_events.sigmoid() for e in world.events[:h]], 1)
        - event.values[:, 0].float()
    ).square()

    def avg(v, mask):
        """Return a finite scalar over valid entries or None when the metric has no support."""
        if not mask.any():
            return None
        out = v[mask].mean()
        require(torch.isfinite(out), "nonfinite score")
        return float(out)

    out = {}
    for j, k in enumerate(records.observed):
        key = (k.parent, k.world, k.root, h, records.keys[-1][j].command_digest)
        require(key not in out, "repeated physical window")
        out[key] = {
            "translation_cmd_l2": float(arm[j].mean()),
            "rotation_cmd_l2": float((a[j, :, 3:6] - u[j, :, 3:6]).norm(dim=-1).mean()),
            "jaw_error": float(jaw[j].mean()),
            "switch_translation_cmd_l2": avg(arm[j], switch[j]),
            "switch_jaw_error": avg(jaw[j], switch[j]),
            "goal_object_delta_mm": avg(d[j], ok[j]),
            "goal_contact_brier": avg(brier[j], event.valid[j, 0]),
        }
    return out


def summarize(scores, seed=71):
    """One seed, one horizon, physical windows keyed in every arm. Lower is better."""
    require(set(scores) == set(MODES) and scores["M00"], "incomplete ablation")
    ref = scores["M00"]
    require(
        len({k[3] for k in ref}) == 1
        and all(s.keys() == ref.keys() for s in scores.values()),
        "mismatched roots or horizons",
    )
    report = {}
    for metric in next(iter(ref.values())):
        parents = defaultdict(list)
        for key in sorted(ref):
            row = [scores[m][key][metric] for m in MODES]
            if all(v is None for v in row):
                continue
            require(
                all(v is not None for v in row) and np.isfinite(row).all(),
                "support changed across modes",
            )
            parents[key[0]].append(row)
        if not parents:
            report[metric] = None
            continue
        x = np.stack([np.mean(v, axis=0) for v in parents.values()])
        rng = np.random.default_rng(seed)
        draws = rng.integers(len(x), size=(2000, len(x)))
        entry = {"parents": len(x), "windows": sum(map(len, parents.values()))}
        for i, mode in enumerate(MODES):
            delta = x[:, i] - x[:, 0]
            ci = (
                np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist()
                if len(x) > 1
                else None
            )
            entry[mode] = {
                "mean": float(x[:, i].mean()),
                "delta_vs_M00": float(delta.mean()),
                "paired_ci95": ci,
            }
        means = {mode: x[:, i] for i, mode in enumerate(MODES)}
        contrasts = {
            "W_to_A": (means["M10"] - means["M00"] + means["M11"] - means["M01"]) / 2,
            "A_to_W": (means["M01"] - means["M00"] + means["M11"] - means["M10"]) / 2,
            "interaction": means["M11"] - means["M10"] - means["M01"] + means["M00"],
        }
        entry["contrasts"] = {
            key: {
                "delta": float(v.mean()),
                "ci95": np.quantile(v[draws].mean(1), [0.025, 0.975]).tolist()
                if len(v) > 1
                else None,
            }
            for key, v in contrasts.items()
        }
        report[metric] = entry
    return report
