"""Aggregate signed targets without exporting identities or predictions. No training."""

import argparse
import json
from collections import Counter

import numpy as np
import torch

from exwm_core.bridge.manifest import require
from exwm_core.model.predictor_supervision import D293_EVENTS

from .code import osc_tokens
from .conditions import decode_tokens
from .data import Fit
from .fitpack import PortableFit


def distribution(x):
    """Summarize a one-dimensional numeric sample by mean, extremes, median and tail quantiles."""
    a = np.asarray(x, dtype=float)
    return dict(
        zip(
            ("min", "p05", "median", "p95", "max"),
            np.quantile(a, [0, 0.05, 0.5, 0.95, 1]).tolist(),
            strict=True,
        )
    ) | {"mean": float(a.mean())}


def summarize(f):
    """Traverse verified prefixes and deduplicate issued physical ticks. Return coverage, sampling exposure and WC1 errors."""
    d = f.d
    out = {
        "scope": "D293 fit, no development, confirmation or blind samples",
        "lag": f.lag,
        "fit_windows": len(d["source"]),
        "parents": len(np.unique(d["ancestor"])),
        "routes": {str(k): v for k, v in Counter(d["route"].tolist()).items()},
        "unique_images_per_view": len(np.unique(d["frame"])),
        "horizons": {},
    }
    unique = {}
    for h, k in f.pools.items():
        events = []
        masks = []
        xyz = []
        for start in range(0, len(k), 768):
            r = f.records(h, k[start : start + 768])
            e = r.events.global_events
            events.append(e.values[:, 0].numpy())
            masks.append(e.valid[:, 0].numpy())
            pos = r.boundary.position
            require(
                pos.valid[:, 0, :, :5].all()
                and not r.boundary.position_is_com[:, :5].any(),
                "D293 object origin evidence",
            )
            xyz.append(pos.values[:, 0, :, :5].numpy())
        values = np.concatenate(events)
        valid = np.concatenate(masks)
        pos = np.concatenate(xyz)
        motion = np.linalg.norm(pos[:, 1:] - pos[:, :1], axis=-1).max((1, 2)) * 1000
        commands = d["commands"][k, :h]
        jaw = commands[:, :, 6]
        prev = np.column_stack([d["past"][k, -1, 6], jaw[:, :-1]])
        parents = d["ancestor"][k]
        ids = d["source"][k, None] + np.arange(h)
        events_by_name = {}
        for i, name in enumerate(D293_EVENTS):
            hit = (values[:, :, i] > 0) & valid[:, :, i]
            events_by_name[name] = {
                "positive": int(hit.sum()),
                "valid": int(valid[:, :, i].sum()),
                "unique_positive": len(np.unique(ids[hit])),
                "positive_parents": len(np.unique(parents[hit.any(1)])),
            }
        for ri, ci in np.ndindex(ids.shape):
            key = int(ids[ri, ci])
            row = (
                int(parents[ri]),
                tuple(commands[ri, ci].tolist()),
                float(prev[ri, ci]),
                tuple(values[ri, ci].tolist()),
                tuple(valid[ri, ci].tolist()),
            )
            require(
                unique.setdefault(key, row) == row,
                "same physical tick has inconsistent permissions or labels",
            )
        count = np.unique(parents, return_counts=True)[1]
        q = 24576 * (0.25 if h == 2 else 0.75) * 16 / (len(count) * count)
        out["horizons"][h] = {
            "roots": len(k),
            "parents": len(count),
            "windows_per_parent": distribution(count),
            "ticks": len(k) * h,
            "routes": {str(j): v for j, v in Counter(d["route"][k].tolist()).items()},
            "unique_ticks": len(np.unique(ids)),
            "first_switch": int((jaw[:, 0] != prev[:, 0]).sum()),
            "switch_windows": int((jaw != prev).any(1).sum()),
            "peak_object_motion_mm": distribution(motion),
            "near_static_le_0p1mm": int((motion <= 0.1).sum()),
            "move_ge_5mm": int((motion >= 5).sum()),
            "events": events_by_name,
            "planned_expected_exposures_per_window_at_global16": distribution(
                np.repeat(q, count)
            ),
            "sampling_inverse_concentration_windows": float(
                len(count) ** 2 / np.sum(1 / count)
            ),
        }
    values = list(unique.values())
    events = np.array([v[3] for v in values])
    valid = np.array([v[4] for v in values], bool)
    u = torch.tensor([v[1] for v in values], dtype=torch.float32)
    prev = np.array([v[2] for v in values])
    err = (decode_tokens(osc_tokens(u)) - u).abs()
    out["deduplicated"] = {
        "issued_ticks": len(values),
        "seconds": len(values) * 0.05,
        "clock_ms": 50,
        "close_switches": int(((prev < 0) & (u[:, 6].numpy() > 0)).sum()),
        "open_switches": int(((prev > 0) & (u[:, 6].numpy() < 0)).sum()),
        "osc_nonzero_rotation_components": int(torch.count_nonzero(u[:, 3:6])),
        "wc1_max_abs_normalized_error": err.max(0).values.tolist(),
        "arm_mean": u[:, :6].mean(0).tolist(),
        "arm_sd": u[:, :6].std(0, unbiased=False).tolist(),
        "events": {
            name: {
                "valid": int(valid[:, i].sum()),
                "positive": int(((events[:, i] > 0) & valid[:, i]).sum()),
            }
            for i, name in enumerate(D293_EVENTS)
        },
    }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fit-pack")
    g.add_argument("--physical-dir")
    a = p.parse_args()
    print(
        json.dumps(
            summarize(PortableFit(a.fit_pack) if a.fit_pack else Fit(a.physical_dir)),
            indent=2,
            allow_nan=False,
        )
    )
