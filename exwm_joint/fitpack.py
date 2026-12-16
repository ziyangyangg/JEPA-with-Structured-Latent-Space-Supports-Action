"""Produce a private fit-only view. The default scan hashes every file in RAM.
No mixed split, checkpoint, executable object or remote upload is included.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from dataclasses import fields, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from exwm_core.bridge.manifest import checked, publish, require
from exwm_core.bridge.routes import D293
from exwm_core.model.decoder import Label, SampleKey
from exwm_core.model.predictor_data import D293FingerCalibration, _records
from exwm_core.model.predictor_supervision import BoundaryTargets, EventTargets

from .code import osc_tokens
from .data import PINS, Fit, combine

CONTRACT = Path(__file__).with_name("fit_files.json")


def arrays(blob):
    """Load one NPZ stream into arrays without executing pickled objects."""
    with np.load(blob, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def encoded(items):
    """Serialize sorted contiguous arrays deterministically as NPZ bytes for the signed view."""
    buf = io.BytesIO()
    np.savez(buf, **{k: np.ascontiguousarray(v) for k, v in sorted(items.items())})
    return buf.getvalue()


def pack_physical(k, r):
    """Store indices, [B,1,h,7] commands, WC1 codes, times, prefix masks and physical targets as typed arrays."""
    out = {
        "k": k,
        "u": r.query.u.numpy(),
        "wc1": osc_tokens(r.query.u).numpy().astype("<i2"),
        "ns": np.full(r.prefix.shape, 50000000, dtype="<i8"),
        "prefix": r.prefix.numpy(),
        "event": r.events.global_events.values.numpy(),
        "event_mask": r.events.global_events.valid.numpy(),
    }
    for spec in fields(r.boundary):
        v = getattr(r.boundary, spec.name)
        if isinstance(v, Label):
            out["v_" + spec.name] = v.values.numpy()
            out["m_" + spec.name] = v.valid.numpy()
        else:
            out["b_" + spec.name] = v.numpy()
    return out


def unpack_physical(source, slab):
    """Reconstruct the source keys and teacher tensors from one slab and check the command precision and interval schema."""
    k = slab["k"]

    def tensor(name):
        """Expose one named slab array as a CPU tensor with the original dtype."""
        return torch.from_numpy(slab[name])

    pose = {}
    for f in fields(BoundaryTargets):
        name = f.name
        pose[name] = (
            tensor("b_" + name)
            if "b_" + name in slab
            else Label(tensor("v_" + name), tensor("m_" + name))
        )
    obs = tuple(
        SampleKey(
            str(source.d["ancestor"][j]),
            0,
            f"{source.episode[j]}@{source.step[j]}",
            "observed",
            0,
            "D293_OSC",
            "world",
            (0, 1),
            "D293_fit/physical-v1",
        )
        for j in k
    )
    r = _records(
        obs, ("issued",), slab["u"], slab["ns"], slab["prefix"], BoundaryTargets(**pose)
    )
    h = len(r.keys)
    require(
        np.array_equal(source.d["commands"][k, :h], slab["u"][:, 0])
        and r.prefix.all()
        and np.array_equal(osc_tokens(r.query.u).numpy(), slab["wc1"]),
        "mismatched command view",
    )
    e = EventTargets(
        "D293_V1",
        global_events=Label(tensor("event"), tensor("event_mask")),
        receipts=r.keys,
    )
    e.validate("D293_OSC", tuple(r.prefix.shape))
    return replace(r, events=e)


def build(source, dest=None):
    """Hash and round-trip every fit-only slab. A new private destination enables materialization. Return the manifest."""
    require(source.lag == 2, "fit view requires lag 2")
    target = json.loads(CONTRACT.read_text()) if dest is not None else None
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False, mode=0o700)
    manifest = {
        "source": PINS,
        "lag": 2,
        "files": {},
        "scope": "D293_fit_only",
        "stats": {},
    }

    def emit(name, items):
        """Encode one slab and verify its expected byte count and digest before publishing. Return reloaded arrays."""
        raw = encoded(items)
        meta = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        if target is not None:
            require(target["files"][name] == meta, "data drift " + name)
            publish(dest / name, raw)
        manifest["files"][name] = meta
        return arrays(io.BytesIO(raw))

    d = source.d
    data = {k: v for k, v in d.items() if k not in ("xyz", "rotation", "palm")}
    bank = source.bank
    emit(
        "index.npz",
        dict(
            **data,
            rows=bank.rows,
            episode=source.episode,
            step=source.step,
            prev=source.prev,
            index=source.index,
            slope=bank.tool.slope.numpy(),
            offset=bank.tool.offset_m.numpy(),
            calibration=np.array(sorted(bank.tool.parents)),
        ),
    )
    frames = np.unique(d["frame"])
    for s in np.unique(frames // 2048):
        ids = frames[frames // 2048 == s] % 2048
        # Gathering inside the signed source, not copying original mixed archives.
        x = D293._shard.__wrapped__(bank, int(s))[ids]
        back = emit(f"rgb-{s:03d}.npz", {"ids": ids, "rgb": x})
        require(
            np.array_equal(back["rgb"], x) and np.array_equal(back["ids"], ids),
            "RGB round trip",
        )
        del back, x
    manifest["stats"]["unique_dual_view_frames"] = len(frames)
    for h, rows in source.pools.items():
        n = events = 0
        for start in range(0, len(rows), 768):
            k = rows[start : start + 768]
            r = source.records(h, k)
            arrays_in = pack_physical(k, r)
            decoded = emit(f"h{h}-{start:05d}.npz", arrays_in)
            rr = unpack_physical(source, decoded)
            require(
                r.keys == rr.keys and torch.equal(rr.query.dt_s, r.query.dt_s),
                "clock/receipt roundtrip",
            )
            back = pack_physical(k, rr)
            require(
                set(back) == set(arrays_in)
                and all(
                    np.array_equal(back[j], v, equal_nan=True)
                    for j, v in arrays_in.items()
                ),
                "label roundtrip",
            )
            n += len(k)
            events += int(rr.events.global_events.valid.sum())
            del rr, r, arrays_in, decoded, back
        manifest["stats"][f"h{h}"] = {
            "roots": n,
            "parents": len(source.groups[h]),
            "issued": n * h,
            "valid_event_bits": events,
        }
    if dest is not None:
        require(manifest == target, "incomplete or changed view")
        publish(dest / "COMPLETE.json", manifest)
    return manifest


class FitBank(D293):
    """Observation adapter for the fit-only index and compact multiview RGB shards."""

    def __init__(self, folder, d):
        """Bind a pack directory and index arrays to the native observation interface. Keep only the fit calibration parents."""
        self.root = folder
        self.rows = d["rows"]
        self.data = {
            k: d[k]
            for k in (
                "source",
                "ancestor",
                "prop",
                "past",
                "commands",
                "mask",
                "post",
                "physical",
                "frame",
                "route",
            )
        }
        self.tool = D293FingerCalibration(
            torch.from_numpy(d["slope"]),
            torch.from_numpy(d["offset"]),
            frozenset(d["calibration"].tolist()),
        )

        self._shard = lru_cache(12)(self._read_shard)

    def _read_shard(self, j):
        """Expand signed sparse image IDs into the native 2048-frame lookup layout for this shard."""
        a = arrays(self.root / f"rgb-{j:03d}.npz")
        ids = a["ids"]
        all_ids = self.data["frame"]
        require(
            np.array_equal(np.unique(all_ids[all_ids // 2048 == j] % 2048), ids),
            "RGB frame gap",
        )
        dense = np.zeros((2048, *a["rgb"].shape[1:]), dtype="u1")
        dense[ids] = a["rgb"]
        return dense


class PortableFit(Fit):
    """Strict reader for the 30 files named by fit_files.json. Reuses the original window and sampling methods."""

    def __init__(self, folder):
        """Check the pack and populate horizon pools, predecessor links and exactly one physical target per eligible window."""
        self.folder = Path(folder)
        self.catalog = json.loads(CONTRACT.read_text())
        require(
            self.catalog["source"] == PINS and self.catalog["scope"] == "D293_fit_only",
            "wrong pack",
        )
        for name, meta in self.catalog["files"].items():
            checked(self.folder / name, meta["sha256"])
        d = arrays(self.folder / "index.npz")
        self.bank = FitBank(self.folder, d)
        self.d = self.bank.data
        self.episode, self.step, self.prev, self.index = [
            d[k] for k in ("episode", "step", "prev", "index")
        ]
        self.lag = 2
        self.blocks = {}
        self.pools = {h: np.flatnonzero(self.index == h) for h in (2, 8)}
        self.groups = {}
        self.info = {}
        for h, rows in self.pools.items():
            self.groups[h] = [
                rows[d["ancestor"][rows] == a] for a in np.unique(d["ancestor"][rows])
            ]
            self.info[h] = {
                "with_requested_history": len(rows),
                "parents": len(self.groups[h]),
                "issued_intervals": h * len(rows),
            }
        for name in sorted(self.catalog["files"]):
            if name.startswith("h"):
                slab = arrays(self.folder / name)
                r = unpack_physical(self, slab)
                for i, j in enumerate(slab["k"]):
                    require(
                        j not in self.blocks and self.index[j] == len(r.keys),
                        "duplicate or mismatched horizon",
                    )
                    self.blocks[j] = (r, i)
        require(
            set(self.blocks) == set(np.flatnonzero(self.index)), "missing physical rows"
        )

    def verify_rgb(self):
        """Return the RGB file count. The constructor has already verified every digest."""
        return sum(n.startswith("rgb-") for n in self.catalog["files"])

    def preload(self, chunk=768):
        """Return without allocation because the constructor has already loaded the physical slabs."""
        return

    def records(self, h, k):
        """Gather a nonempty vector of eligible indices into PhysicalRecords for one horizon."""
        k = np.asarray(k)
        require(
            h in self.pools
            and len(k) > 0
            and k.dtype.kind in "iu"
            and all(j in self.blocks and self.index[j] == h for j in k),
            "inadmissible rows",
        )
        return combine([self.blocks[j] for j in k])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical-dir", type=Path, required=True)
    p.add_argument(
        "--private-output",
        type=Path,
        help="write only an explicitly authorized private fit view to a new folder",
    )
    a = p.parse_args()
    result = build(Fit(a.physical_dir), a.private_output)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
