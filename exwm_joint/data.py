"""D293 fit only. The input encoder and target builder never share future windows."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch

from exwm_core.bridge.manifest import BATCH, TRANSFER, checked, require
from exwm_core.bridge.routes import D293, observed
from exwm_core.model.decoder import Label, SampleKey
from exwm_core.model.predictor_data import PhysicalRecords, d293_fit

PINS = json.loads(Path(__file__).with_name("pins.json").read_text())


@dataclass(frozen=True)
class FutureTeacher:
    """Teacher rows are tied to a particular root and issued prefix, even after collation."""

    keys: tuple[SampleKey, ...]
    values: torch.Tensor


def combine(records):
    """Gather packed records by row and concatenate their tensors and time-major identity keys into a single PhysicalRecords batch."""

    def stack(xs):
        """Select one row per cached physical block and concatenate along the observation batch dimension."""
        v = xs[0]
        if torch.is_tensor(v):
            return torch.stack([x[i] for x, (_, i) in zip(xs, records, strict=True)])
        if isinstance(v, Label):
            return Label(stack([x.values for x in xs]), stack([x.valid for x in xs]))
        if v is None and all(x is None for x in xs):
            return None
        raise ValueError("unexpected record schema")

    def cat(xs, **override):
        """Rebuild a nested record with batched tensors and explicit identity overrides."""
        return replace(
            xs[0],
            **{
                f.name: stack([getattr(x, f.name) for x in xs])
                for f in fields(xs[0])
                if f.name not in override
            },
            **override,
        )

    keys = tuple(
        tuple(r.keys[h][i] for r, i in records) for h in range(len(records[0][0].keys))
    )
    rr = [r for r, _ in records]
    query = cat(
        [r.query for r in rr],
        execution_order=tuple(r.query.execution_order[i] for r, i in records),
    )
    events = cat([r.events for r in rr], receipts=keys, schema=rr[0].events.schema)
    return PhysicalRecords(
        tuple(r.observed[i] for r, i in records),
        query,
        keys,
        stack([r.prefix for r in rr]),
        cat([r.boundary for r in rr]),
        events,
    )


class Fit:
    """All row numbers inside this object are *fit-local*. Convert only at the RGB boundary."""

    def __init__(self, physical, lag=2):
        """Verify the signed fit sources and derive disjoint H2 and H8 root pools with valid earlier observations."""
        require(lag in (0, 1, 2, 4, 8), "unsupported history lag")
        self.physical = Path(physical).resolve(strict=True)
        require(
            self.physical.name == "D293_fit" and PINS["windows"] == BATCH,
            "unexpected fold",
        )
        for f, digest in PINS["signed_sources"].items():
            checked(self.physical / f, digest)
        self.bank = bank = D293()
        self.lag = lag
        d = self.d = bank.data
        self.blocks = {}
        src = d["source"]
        with np.load(self.physical / "transitions.npz", allow_pickle=False) as t:
            self.episode = t["episode_uid"][src]
            self.step = t["step"][src].astype(np.int64)
            require(
                np.array_equal(
                    t["parent_id"][src].astype(str), d["ancestor"].astype(str)
                ),
                "parent mismatch",
            )
            command = t["command"]
            allowed = t["physical_gate"] & t["world_valid"]
            signed = t["physics_window_ok"]
        self.prev = np.full(len(src), -1, dtype=np.int64)
        if lag:
            a = np.flatnonzero(d["post"][:, lag - 1] >= 0)
            b = bank.indices(d["post"][a, lag - 1])
            require(
                len(set(b)) == len(b)
                and np.array_equal(self.step[a] + lag, self.step[b])
                and np.array_equal(self.episode[a], self.episode[b])
                and np.array_equal(d["route"][a], d["route"][b])
                and np.array_equal(d["past"][a, lag:], d["past"][b, :-lag])
                and np.array_equal(d["commands"][a, :lag], d["past"][b, -lag:]),
                "invalid predecessor",
            )
            self.prev[b] = a
        full = d["physical"].astype(bool)
        short = (d["post"][:, 1] >= 0) & (d["post"][:, 7] < 0)
        require(
            not (short & full).any() and short.sum() == 744 and full.sum() == 11324,
            "wrong H2/H8 partition",
        )
        self.pools = {}
        self.groups = {}
        self.info = {}
        for h, mask in [(2, short), (8, full)]:
            k = np.flatnonzero(mask)
            ix = src[k, None] + np.arange(h)
            require(
                d["mask"][k, :h].all()
                and (d["post"][k, h - 1] >= 0).all()
                and allowed[ix].all()
                and signed[src[k], : (h.bit_length())].all(),
                "missing command, successor or physical gate",
            )
            np.testing.assert_array_equal(
                command[ix].astype(np.float32), d["commands"][k, :h]
            )
            require(
                (np.abs(d["commands"][k, :h, 6]) == 1).all()
                and (np.abs(d["commands"][k, :h, :6]) <= 1).all(),
                "invalid OSC",
            )
            pool = k if not lag else k[self.prev[k] >= 0]
            self.pools[h] = pool
            self.groups[h] = [
                pool[d["ancestor"][pool] == a] for a in np.unique(d["ancestor"][pool])
            ]
            self.info[h] = {
                "eligible": len(k),
                "with_requested_history": len(pool),
                "parents": len(self.groups[h]),
                "issued_intervals": len(pool) * h,
            }
        self.index = np.zeros(len(src), np.int8)
        for h, k in self.pools.items():
            self.index[k] = h

    def verify_rgb(self):
        """Read and authenticate the RGB shards needed by this fit view. Return the verified file count."""
        for name in self.bank.receipt["shards"]:
            checked(TRANSFER / name, self.bank.receipt["inputs"][name])
        return len(self.bank.receipt["shards"])

    def scale(self):
        """Compute [6] command centers and standard deviations over eligible prefixes. Clamp tiny scales to 0.01."""
        arms = np.concatenate(
            [
                self.d["commands"][k, :h, :6].reshape(-1, 6)
                for h, k in self.pools.items()
            ]
        ).astype(np.float64)
        return torch.tensor(arms.mean(0)).float(), torch.tensor(
            arms.std(0).clip(0.01)
        ).float()

    def draw(self, seed, step, global_batch, *, short_period=4):
        """Draw distinct ancestors, one eligible row per ancestor, using the shared step seed. Return horizon and global row indices [B]. All ranks use the same deterministic global draw, with distinct parents."""
        require(short_period in (4, 16), "unknown prefix schedule")
        h = 2 if step % short_period == short_period - 1 else 8
        groups = self.groups[h]
        require(0 < global_batch <= len(groups), "too many rows for distinct ancestors")
        rng = np.random.default_rng([seed, step])
        return h, np.array(
            [
                rng.choice(groups[i])
                for i in rng.choice(len(groups), size=global_batch, replace=False)
            ]
        )

    def records(self, h, k):
        """Return verified PhysicalRecords with commands [B,1,h,7], boundaries 0..h and events 1..h. Reject off-pool indices."""
        k = np.asarray(k)
        require(
            h in (2, 8)
            and k.ndim == 1
            and len(k) > 0
            and k.dtype.kind in "iu"
            and (k >= 0).all()
            and (k < len(self.index)).all()
            and (self.index[k] == h).all(),
            "outside signed fit pool",
        )
        if all(i in self.blocks for i in k):
            return combine([self.blocks[i] for i in k])
        r = d293_fit(
            self.physical,
            tuple(map(int, self.d["source"][k])),
            h=h,
            include_events=True,
        )
        np.testing.assert_array_equal(
            r.query.u[:, 0].numpy(), self.d["commands"][k, :h]
        )
        require(
            r.prefix.all()
            and r.events.receipts == r.keys
            and all(
                a.root == f"{self.episode[i]}@{self.step[i]}"
                and a.parent == str(self.d["ancestor"][i])
                for a, i in zip(r.observed, k, strict=True)
            ),
            "broken execution lineage",
        )
        return r

    def preload(self, chunk=1024):
        """Optional CPU cache. Avoid repeatedly unzipping the same NPZ in a training loop."""
        for h, rows in self.pools.items():
            for start in range(0, len(rows), chunk):
                k = rows[start : start + chunk]
                r = self.records(h, k)
                for i, j in enumerate(k):
                    self.blocks[j] = (r, i)

    @torch.no_grad()
    def batch(self, net, h, k, device, *, with_history=True):
        """Encode B roots into current state, prior roots, teacher records and a dictionary of detached [B,8,96] visual endpoints."""
        records = self.records(h, k).to(device)

        def obs(rows, keys):
            """Gather RGB and robot histories for row IDs, compile the observation and apply training-fold finger calibration."""
            _, root, _ = observed(
                net, self.bank.window(self.bank.rows[rows], device), keys, decode=False
            )
            return self.bank.calibrate(root)

        root = obs(k, records.observed)
        history = ()
        if self.lag and with_history:
            p = self.prev[k]
            keys = tuple(
                replace(key, root=f"{self.episode[j]}@{self.step[j]}")
                for j, key in zip(p, records.observed, strict=True)
            )
            history = (obs(p, keys),)
        future = {}
        for end in sorted({2, h}):
            rows = self.d["post"][k, end - 1]
            j = self.bank.indices(rows)
            require(
                np.array_equal(self.episode[j], self.episode[k])
                and np.array_equal(self.step[j], self.step[k] + end)
                and np.array_equal(
                    self.d["past"][j, -end:], self.d["commands"][k, :end]
                ),
                "future teacher lineage",
            )
            teacher = net.encode(self.bank.window(rows, device)).latent.values[:, :8]
            future[end] = FutureTeacher(records.keys[end - 1], teacher.detach())
        return root, history, records, future
