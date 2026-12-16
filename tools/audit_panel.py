"""Small stratified fit-only smoke panel. It cannot select a checkpoint or estimate benchmark performance."""

import argparse
import json
import os

import numpy as np
import torch
from audit_frontend import base

from exwm_core.bridge.manifest import require
from exwm_joint.data import Fit
from exwm_joint.loss import signed_targets


def choose(fit, n):
    """Select n different ancestors per diagnostic stratum. Return label and row pairs without reusing an ancestor."""
    d = fit.d
    k = fit.pools[8]
    post = fit.bank.indices(d["post"][k, 7])
    motion = np.linalg.norm(d["xyz"][post] - d["xyz"][k], axis=-1).max(-1) * 1000
    switch = d["past"][k, -1, 6] != d["commands"][k, 0, 6]
    rng = np.random.default_rng(71)
    seen = set()
    chosen = []
    for label, mask in (
        ("switch", switch),
        ("expert_recovery", (d["route"][k] == 12) & ~switch),
        ("object_move", (motion >= 5) & ~switch),
        ("near_static", (motion <= 0.1) & ~switch),
    ):
        got = 0
        for j in rng.permutation(k[mask]):
            mother = d["ancestor"][j]
            if mother in seen:
                continue
            seen.add(mother)
            chosen.append((label, int(j)))
            got += 1
            if got == n:
                break
        require(got == n, "insufficient independent roots")
    return chosen


@torch.no_grad()
def main():
    """Evaluate the signed partial overlay on a stratified fit-only panel and print root and stratum metrics."""
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostic-overlay", required=True)
    a = p.parse_args()
    fit = Fit(os.environ["EXWM_PHYSICAL"])
    w = base(a.diagnostic_overlay)
    rows = choose(fit, 3)
    results = {}
    for label, i in sorted(rows, key=lambda v: v[1]):
        root, _, r, fut = fit.batch(w, 8, np.array([i]), "cpu", with_history=False)
        y = signed_targets(root, r)
        pred = w.predictor(root, r.query, emit_code=True)
        for step, keys in enumerate(r.keys, 1):
            pred.check_keys(step, keys)
        t = y.boundary.position
        x = t.values[0, 0, :, :16]
        take = t.valid[0, 0, :, :16].all(-1).all(0)
        require(take.sum() == 5, "missing match")
        pos = torch.stack([s.physical.origin_ref[0, :16] for s in pred.states])
        delta = x[1:] - x[:1]
        diff = pos[1:] - pos[:1]

        def mm(v, take=take):
            """Compute mean Euclidean position error in millimetres over selected body slots."""
            return float(v[..., take, :].norm(dim=-1).mean() * 1000)

        v = pred.latent(8)[:, 0, :8]
        target = fut[8].values
        initial = root.canonical()[:, :8]
        event = y.events.global_events
        prob = torch.stack([ev.global_events.sigmoid()[0] for ev in pred.events])
        valid = event.valid[0, 0]
        brier = (prob - event.values[0, 0].float()).square()[valid].mean()
        row = {
            "h0_mm": mm(pos[0] - x[0]),
            "h8_mm": mm(pos[8] - x[8]),
            "h8_copy_mm": mm(pos[0] - x[8]),
            "delta_ade_mm": mm(diff - delta),
            "zero_ade_mm": mm(delta),
            "h8_max_object_motion_mm": float(delta[-1, take].norm(dim=-1).max() * 1000),
            "visual_mse": float((v - target).square().mean()),
            "copy_visual_mse": float((initial - target).square().mean()),
            "event_brier": float(brier),
            "valid_bits": int(valid.sum()),
        }
        results.setdefault(label, []).append(row)

    def avg(rr):
        """Aggregate per-root metrics within one preselected stratum."""
        return {name: float(np.mean([r[name] for r in rr])) for name in rr[0]}

    doc = {
        "scope": "g09 128 diagnostic, fit-only non-random strata, not a development result",
        "roots": len(rows),
        "separate_parents": len(rows),
        "sample_seed": 71,
        "groups": {k: avg(v) for k, v in results.items()},
        "rows": results,
    }
    print(json.dumps(doc, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
