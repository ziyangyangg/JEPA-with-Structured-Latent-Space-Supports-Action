"""Read-only per-use label views. Never promote a finite difference or a missing field."""

from __future__ import annotations

import numpy as np

from .code import osc_tokens
from .loss import signed_targets
from .task import TASK


def signed_views(root, r):
    """For a record obtained through Fit/PortableFit. No label is an observation input."""
    targets = signed_targets(root, r)
    u = r.query.u[:, 0]
    return {
        "identity": r.keys,
        "BC": {"commands": u, "issued_prefix": r.prefix[:, 0]},
        "Trajectory": {
            "position": targets.boundary.position,
            "rotation": targets.boundary.rotation,
            "frame": "world",
            "units": "m, R_world_from_body",
            "dt_ns": 50000000,
        },
        "Jacobian": {
            "A": None,
            "B": None,
            "reason": "no same-snapshot signed state/action interventions",
        },
        "Code": {
            "INTENT": {"instruction": TASK["instruction"], "task_id": TASK["id"]},
            "OSC": {"continuous": u, "tokens": osc_tokens(u)},
            "DYNAMICS": {
                "velocity": targets.boundary.velocity,
                "omega": targets.boundary.omega,
            },
            "CONTACT": targets.events.global_events,
            "causal_pair": None,
        },
        "Joint": {
            "targets": targets,
            "reward": None,
            "episode_outcome": None,
            "signed": r.prefix,
        },
    }


def directional_review(
    key, delta, values, noise, *, replay_ok, receipt_ok, mode_stable, source_mask
):
    """Numerical screening of an already paired R03-style continuous output, never training authority.
    Rows are [nominal, -eps, +eps, -2eps, +2eps]. Columns are matching SI coordinates.
    Supply tangent vectors relative to nominal for rotations, never quaternion differences.
    """
    if (
        set(key)
        != {
            "source",
            "ancestor",
            "snapshot",
            "world",
            "j",
            "h",
            "field",
            "axis",
            "unit",
            "kind",
        }
        or key["kind"] not in ("A", "B")
        or not 0 <= key["j"] < key["h"]
    ):
        raise ValueError("incomplete physical identity")
    if any(not isinstance(x, bool) for x in (replay_ok, receipt_ok, mode_stable)):
        raise ValueError("explicit evidence required")
    x = np.asarray(values, dtype=np.float64)
    gate = np.asarray(source_mask)
    n = np.asarray(noise, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[0] != 5
        or not np.isfinite(x).all()
        or not np.isfinite(delta)
        or delta <= 0
        or gate.dtype != np.bool_
        or gate.shape != x.shape[1:]
        or n.shape != gate.shape
        or not (np.isfinite(n) & (n > 0)).all()
    ):
        raise ValueError(
            "signed masks, two real amplitudes and positive noise floors required"
        )
    slopes = []
    checks = {
        "source": gate,
        "replay": np.full_like(gate, replay_ok),
        "receipt": np.full_like(gate, receipt_ok),
        "contact_mode": np.full_like(gate, mode_stable),
    }
    for j, scale in [(1, 1), (3, 2)]:
        minus, plus = x[j], x[j + 1]
        span = plus - minus
        checks[f"signal_{scale}"] = np.abs(span) > 5 * n
        checks[f"symmetry_{scale}"] = np.abs(plus + minus - 2 * x[0]) <= 0.20 * np.abs(
            span
        )
        slopes.append(span / (2 * scale * delta))
    checks["dose"] = np.abs(slopes[0] - slopes[1]) <= 0.20 * np.minimum(
        np.abs(slopes[0]), np.abs(slopes[1])
    )
    keep = np.logical_and.reduce(list(checks.values()))
    return {
        "key": key,
        "can_train": False,
        "finite_response": x[2] - x[1],
        "mask": keep,
        "slope": np.where(keep, slopes[0], np.nan),
        "rejected_by": {k: ~v for k, v in checks.items()},
    }
