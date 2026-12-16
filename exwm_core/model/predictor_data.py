"""Read-only fit adapters for the V9 physical and interval event objectives.

Keep independent source receipts and H0-only assignments on the teacher side.
All coordinates are world SI unless explicitly palm-local. Never expose future
eligibility, poses, controller feedback or object names to the transition.
B roots, L branches, H intervals, K=H+1 boundaries, J=19, P=6 material points.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from . import decoder as d
from .predictor import StepRoot
from .predictor_supervision import (
    D293_EVENTS,
    L3_EVENTS,
    BoundaryTargets,
    EventTargets,
    PredictorTargets,
)
from .predictor_supervision import TrajectoryFamily as TF
from .predictor_v9 import CommandBatch, Run


@dataclass(frozen=True)
class PhysicalRecords:
    """Teacher order is padded environment[0:16], palm, left, right until assemble."""

    observed: tuple[d.SampleKey, ...]  # [B], obtained from source metadata
    query: CommandBatch  # [B,L,H,A], only this and H0 are used for physical prediction
    keys: tuple[tuple[d.SampleKey, ...], ...]  # [H][B*L] actual issued prefixes
    prefix: Tensor  # bool [B,L,H] contiguous physical eligibility
    boundary: BoundaryTargets  # [B,L,K,J,...], source body order

    events: EventTargets | None = None  # [B,L,H,...], source order, fit teachers only

    def h0(self) -> d.DecoderTargets:
        """Create a B-row root target. No H>0 field is passed to RootMatcher."""
        t = self.boundary

        def root_label(lab: d.Label) -> d.Label:
            """Restrict one common teacher field to the first branch's H0."""
            return d.Label(lab.values[:, 0, 0], lab.valid[:, 0, 0])

        pos = root_label(t.position)
        com = t.position_is_com[..., None]
        return d.DecoderTargets(
            0,
            "world",
            tuple(k.root for k in self.observed),
            tuple(k.parent for k in self.observed),
            torch.zeros(len(self.observed), device=com.device, dtype=torch.bool),
            keys=self.observed,
            origin_ref=d.Label(pos.values, pos.valid & ~com),
            com_ref=d.Label(pos.values, pos.valid & com),
            rotation_ref_from_body=root_label(t.rotation),
        )

    def to(self, device: torch.device | str) -> PhysicalRecords:
        """Move numeric arrays together. Keys and the external branch order stay on CPU."""
        q = self.query

        def move(a: Tensor | d.Label) -> Tensor | d.Label:
            """Move masks and values in lockstep, preserving dtype."""
            if isinstance(a, d.Label):
                return d.Label(a.values.to(device), a.valid.to(device))
            return a.to(device)

        t = self.boundary
        events = self.events
        if events is not None:
            events = replace(
                events,
                **{
                    name: move(lab)
                    for name in ("edges", "dual", "global_events")
                    if (lab := getattr(events, name)) is not None
                },
            )
        return replace(
            self,
            query=CommandBatch(
                q.u.to(device), q.dt_s.to(device), q.known.to(device), q.execution_order
            ),
            prefix=self.prefix.to(device),
            events=events,
            boundary=BoundaryTargets(
                **{f.name: move(getattr(t, f.name)) for f in fields(t)}
            ),
        )


def _records(
    observed: tuple[d.SampleKey, ...],
    branches: tuple[str, ...],
    u: np.ndarray,
    elapsed: np.ndarray,
    physical: np.ndarray,
    t: BoundaryTargets,
) -> PhysicalRecords:
    """Freeze [B,L,H,A] source commands as little-endian FP32 prefix hashes.

    Masks attached to K boundaries are independent of the command clock. A
    physical failure invalidates the suffix even if later data are finite.
    """
    b, l, h, _ = u.shape
    raw = np.ascontiguousarray(u, dtype="<f4")
    if (
        len(observed) != b
        or len(branches) != l
        or len(set(branches)) != l
        or physical.shape != (b, l, h)
    ):
        raise ValueError("Mismatched command manifest")
    query = CommandBatch.from_ns(torch.tensor(raw), torch.tensor(elapsed), branches * b)
    keys = tuple(
        tuple(
            replace(
                root,
                branch=branch,
                horizon=step,
                command_digest=hashlib.sha256(raw[i, j, :step].tobytes()).hexdigest(),
            )
            for i, root in enumerate(observed)
            for j, branch in enumerate(branches)
        )
        for step in range(1, h + 1)
    )
    return PhysicalRecords(
        observed,
        query,
        keys,
        torch.as_tensor(physical, dtype=torch.bool).cumprod(-1).bool(),
        t,
    )


def _storage(b: int, l: int, h: int) -> BoundaryTargets:
    """Allocate source tensors. Missing measurements start with false masks, not zero truth."""

    def empty(*tail: int, rotation: bool = False) -> d.Label:
        """FP32 boundary values. Rotations have a single validity bit per matrix."""
        dims = (b, l, h + 1, *tail)
        return d.Label(
            torch.zeros(dims),
            torch.zeros(dims[:-2] if rotation else dims, dtype=torch.bool),
        )

    return BoundaryTargets(
        empty(19, 3),
        empty(19, 3, 3, rotation=True),
        empty(19, 3),
        empty(19, 3),
        torch.zeros(b, 19, dtype=torch.bool),
        torch.zeros(b, 19, dtype=torch.bool),
        empty(19, 6, 3),
        empty(16, 3),
        empty(1),
        torch.full((b, 19), TF.UNAVAILABLE, dtype=torch.long),
        torch.full((b, 2), -1, dtype=torch.long),
    )


def _put(label: d.Label, where: tuple, values: np.ndarray) -> None:
    """Copy verified world-coordinate observations, requiring the exact destination shape."""
    x = torch.tensor(values, dtype=torch.float32)
    if x.shape != label.values[where].shape or not torch.isfinite(x).all():
        raise ValueError("Unexpected teacher shape or non-finite physical value")
    label.values[where] = x
    label.valid[where] = True


def interval_any(bits: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[25*H,...] bool at 2 ms -> [H,...] (occurred, ascertainable) at 50 ms.

    One observed positive proves presence. A negative needs all 25 samples.
    Do not derive the simultaneous dual bit from two independent interval ORs.
    """
    if (
        bits.dtype != np.bool_
        or known.dtype != np.bool_
        or bits.shape != known.shape
        or not bits.ndim
        or len(bits) == 0
        or len(bits) % 25
    ):
        raise ValueError("Expected aligned 25-substep boolean intervals")
    shape = (-1, 25, *bits.shape[1:])
    positive = (bits & known).reshape(shape).any(1)
    return positive, positive | known.reshape(shape).all(1)


def _l3_events(y: dict, ids: list[int], live: np.ndarray) -> tuple[d.Label, d.Label]:
    """One signed L3 execution -> H x (19 x 19 x 3, 16) before H0 matching.

    The V2 reader certifies dense substeps on each physical interval. Indices
    0,1,2 are palm, left, right, followed by scene bodies. Only edge_ij rows
    carry evidence. The -1 in the span table is a compound actor, not a body.
    V2 defines sliding as loaded (>1e-5 N) AND mean tangential speed >2 mm/s.
    Thus a known unloaded substep is a negative for this specific predicate.
    """
    h = len(live)
    pairs = y["edge_ij"]
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.dtype.kind not in "iu"
        or (pairs < 0).any()
        or (pairs >= len(ids)).any()
        or (pairs[:, 0] >= pairs[:, 1]).any()
        or len(np.unique(pairs, axis=0)) != len(pairs)
    ):
        raise ValueError("Invalid L3 unordered pair dictionary")
    sub = 25 * h
    bits = np.stack([y[k][:sub] for k in L3_EVENTS], axis=-1)
    dual = y["dual"][:sub]
    if (
        bits.shape != (sub, len(pairs), 3)
        or dual.shape != (sub, len(ids) - 3)
        or bits.dtype != np.bool_
        or dual.dtype != np.bool_
        or live.dtype != np.bool_
    ):
        raise ValueError("Invalid L3 V2 substep evidence")
    observed = np.repeat(np.logical_and.accumulate(live), 25)
    active, loaded, slide = np.moveaxis(bits, -1, 0)
    if (((slide & ~loaded) | (loaded & ~active)) & observed[:, None]).any():
        raise ValueError("Inconsistent L3 load/slide evidence")
    lookup = {tuple(pair): i for i, pair in enumerate(pairs)}
    for obj in range(3, len(ids)):
        # Cross-check the independently stored dual on the very same 2 ms clock.
        if (1, obj) in lookup and (2, obj) in lookup:
            simultaneous = loaded[:, lookup[1, obj]] & loaded[:, lookup[2, obj]]
            if ((dual[:, obj - 3] != simultaneous) & observed).any():
                raise ValueError("Dual must be simultaneous load on the same object")

    def aggregate(a):
        """Keep the signed coverage of all live substeps. Dead suffix is unknown."""
        mask = np.broadcast_to(observed.reshape(sub, *([1] * (a.ndim - 1))), a.shape)
        return interval_any(a, mask)

    values, valid = aggregate(bits)
    dv, dm = aggregate(dual)
    e = np.zeros((h, 19, 19, 3), bool)
    m = np.zeros_like(e)
    i, j = np.asarray(ids)[pairs].T
    e[:, i, j] = e[:, j, i] = values
    m[:, i, j] = m[:, j, i] = valid
    v = np.zeros((h, 16), bool)
    known = np.zeros_like(v)
    v[:, ids[3:]], known[:, ids[3:]] = dv, dm
    return (
        d.Label(torch.tensor(e, dtype=torch.float32), torch.from_numpy(m)),
        d.Label(torch.tensor(v, dtype=torch.float32), torch.from_numpy(known)),
    )


def _d293_events(folder: Path, src, ix: np.ndarray, live: np.ndarray) -> EventTargets:
    """D293_fit v1 transition rows [B,H] -> global Label [B,1,H,6].

    Resolve the eight-bit dictionary against the release summary. Reconstruct
    signed inclusive spans as an independent check of column order and tick
    alignment. These are transition rows, never RGB frame or H+1 indices.
    """
    names = (*D293_EVENTS, "plate_motion", "bowl_motion")
    raw, known = src["events"], src["event_valid"]
    meta = json.loads((folder / "summary.json").read_text())
    if (
        raw.shape != (46300, 8)
        or raw.dtype != np.bool_
        or known.shape != raw.shape
        or known.dtype != np.bool_
        or dict(zip(names, known.sum(0))) != meta["event_known"]
        or dict(zip(names, (raw & known).sum(0))) != meta["event_positive"]
    ):
        raise ValueError("Unrecognized D293_V1 event dictionary or coverage")
    check = np.zeros_like(raw)
    episodes = src["episode_uid"]
    with (folder / "event_spans.jsonl").open() as spans:
        for line in spans:
            name, lo, hi, *_ = json.loads(line)
            col = names.index(name)
            if (
                not 0 <= lo <= hi < len(raw)
                or episodes[lo] != episodes[hi]
                or check[lo : hi + 1, col].any()
            ):
                raise ValueError("Bad D293 transition span")
            check[lo : hi + 1, col] = True
    if not np.array_equal(check & known, raw & known):
        raise ValueError("D293 event span and transition mismatch")
    cols = [names.index(name) for name in D293_EVENTS]
    mask = known[ix][..., cols] & np.logical_and.accumulate(live, axis=1)[..., None]
    label = d.Label(
        torch.tensor((raw[ix][..., cols] & mask)[:, None], dtype=torch.float32),
        torch.tensor(mask[:, None]),
    )
    return EventTargets("D293_V1", global_events=label)


def l3_fit(
    ds,
    roots: tuple[str, ...],
    *,
    h: int = 8,
    world: int = 0,
    branches: tuple[str, ...] | None = None,
    material_objects: bool = True,
    include_events: bool = False,
) -> PhysicalRecords:
    """Read approved L3 main/extension fit roots of ONE driver via its verified reader.

    Bind the six source anchors (+x,+y,+z,-x,-y,-z in the collision primitive)
    to the matching six model outputs. Set material_objects=False to use only
    origin motion for objects if the upstream anchor ordering is not certified.
    """
    from Code.L3_v2.reader import ROLES

    from .latent_physics import l3_anchors

    if not roots or not 1 <= h <= 8:
        raise ValueError("Expected fit roots and H in 1..8")
    branches = tuple(ROLES) if branches is None else tuple(branches)
    b, l = len(roots), len(branches)
    t = _storage(b, l, h)
    u = np.empty((b, l, h, 4))
    elapsed = np.empty((b, l, h), np.int64)
    ok = np.empty((b, l, h), bool)
    keys = []
    if include_events:

        def empty(*tail):
            """Unobserved/padded slots are never negative evidence."""
            size = (b, l, h, *tail)
            return d.Label(
                torch.zeros(size, dtype=torch.float32),
                torch.zeros(size, dtype=torch.bool),
            )

        events = EventTargets("L3_V2", edges=empty(19, 19, 3), dual=empty(16))
    for i, key in enumerate(roots):
        rec = ds.records[key]
        if (
            rec["split"] != "fit"
            or rec["eligible"] != "1"
            or rec["driver"] != ds.records[roots[0]]["driver"]
        ):
            raise ValueError("One eligible L3 fit interface per batch required")
        cur = ds.read_history(key, 0, world=world)["current"]
        keys.append(
            d.SampleKey(
                rec["ancestor"],
                world,
                key,
                "observed",
                0,
                "L3_" + rec["driver"],
                "world",
                (0, 1),
                ds.revision,
            )
        )
        reference = None
        for j, branch in enumerate(branches):
            q = ds.read_query(key, branch, h, world=world)
            y = ds.read_target(key, branch, world=world)
            if q["dt_s"] != 0.05:
                raise ValueError("Unexpected reader frequency")
            # L3 timestamps are FP64 seconds. Round boundary times to integer
            # nanoseconds before taking differences and validating the clock.
            ns = np.rint((y["time"][: h + 1] - cur["time"][-1]) * 1e9).astype(np.int64)
            if ns[0] != 0:
                raise ValueError("L3 query does not start at the observation boundary")
            elapsed[i, j] = np.diff(ns)
            u[i, j] = q["command"]
            ok[i, j] = y["physical_ok"][:h]
            current = tuple(
                y[name][0] for name in ("origin", "R", "v_origin", "omega", "com")
            ) + (y["local_anchors"],)
            if reference is not None:
                for first, next_root in zip(reference, current, strict=True):
                    np.testing.assert_allclose(first, next_root, atol=1e-8, rtol=0)
            reference = current
            n = y["origin"].shape[1] - 3
            if not 0 < n <= 16:
                raise ValueError("Unsupported number of environmental bodies")
            ids = [16, 17, 18, *range(n)]
            if include_events:
                # Same reader call, branch, query digest, and [H0,Hh) clock as physics.
                edge, dual = _l3_events(y, ids, ok[i, j])
                for dst, src in ((events.edges, edge), (events.dual, dual)):
                    dst.values[i, j], dst.valid[i, j] = src.values, src.valid
            # Verify the handle geometry before using local Y- and Y+ points
            # of the two opposed fingers. Centre distance is NOT aperture.
            np.testing.assert_allclose(
                y["local_anchors"][:3],
                l3_anchors(torch.empty((), dtype=torch.float64)).numpy(),
                atol=1e-8,
                rtol=0,
            )
            active = np.r_[True, np.logical_and.accumulate(ok[i, j])]
            r = y["R"][: h + 1]
            o = y["origin"][: h + 1]
            points = y["points"][: h + 1]
            np.testing.assert_allclose(
                points[active],
                (o[:, :, None] + y["local_anchors"] @ r.swapaxes(-1, -2))[active],
                atol=1e-6,
                rtol=0,
            )
            # A dead suffix can contain invalid/NaN simulator output. Restrict
            # every copy and consistency check to the accepted contiguous prefix.
            end = int(active.sum())
            for label, name in (
                (t.position, "origin"),
                (t.rotation, "R"),
                (t.velocity, "v_origin"),
                (t.omega, "omega"),
                (t.points, "points"),
            ):
                _put(label, (i, j, slice(end), ids), y[name][:end])
            relative = (y["com"][:end, 3:] - o[:end, 0:1]) @ r[:end, 0]
            _put(t.relative, (i, j, slice(end), slice(n)), relative)
            gap = np.linalg.norm(
                points[:end, 1, 4] - points[:end, 2, 1], axis=-1, keepdims=True
            )
            _put(t.finger_gap, (i, j, slice(end)), gap)
            t.finger_points[i] = torch.tensor([4, 1])
            t.trajectory_family[i, ids] = TF.MATERIAL_POINT
            if not material_objects:
                t.trajectory_family[i, :n] = TF.ORIGIN
    records = _records(tuple(keys), branches, u, elapsed, ok, t)
    return (
        replace(records, events=replace(events, receipts=records.keys))
        if include_events
        else records
    )


def d293_fit(
    folder: Path, indices: tuple[int, ...], *, h: int = 8, include_events: bool = False
) -> PhysicalRecords:
    """Read actual OSC actions [B,1,H,7] and H+1 boundaries from D293_fit.

    These are factual executed sequences, never an H8 precommitment claim.
    Each start needs 16 historical transitions. No simulated qvel or visual
    visibility is interpreted as a future hand velocity label.
    """
    from scipy.spatial.transform import Rotation

    if folder.resolve().name != "D293_fit" or not indices or not 1 <= h <= 8:
        raise ValueError("Use D293_fit and one or more complete H1..H8 windows")
    with (
        np.load(folder / "transitions.npz", allow_pickle=False) as src,
        np.load(folder / "proprio.npz", allow_pickle=False) as p,
        np.load(folder / "world.npz", allow_pickle=False) as w,
    ):
        rows = np.asarray(indices, dtype=np.int64)
        ix = rows[:, None] + np.arange(h)
        episode = src["episode_uid"]
        step = src["step"]
        frames = src["frame"]
        if (
            len(episode) != 46300
            or (rows < 16).any()
            or (ix >= len(episode)).any()
            or (step[rows] < 16).any()
            or (episode[rows - 16] != episode[rows]).any()
            or (frames[rows] - frames[rows - 16] != 16).any()
            or (episode[ix] != episode[rows, None]).any()
            or (step[ix] != step[rows, None] + np.arange(h)).any()
            or (frames[ix] != frames[rows, None] + np.arange(h)).any()
        ):
            raise ValueError("Incomplete history or D293 window crosses a reset")
        f = frames[rows, None] + np.arange(h + 1)  # [B,K] global state indices
        elapsed = np.diff(p["time_ns"][f].astype(np.int64), axis=1)[:, None]
        u = src["command"][ix]
        np.testing.assert_array_equal(u, p["previous_command"][f[:, 1:]])
        ok = src["physical_gate"][ix] & src["world_valid"][ix] & w["valid"][f[:, 1:]]
        if not w["valid"][f[:, 0]].all():
            raise ValueError("Missing D293 root")
        for j, end in enumerate((1, 2, 4, 8)):
            if end <= h:
                ok[:, end - 1] &= src["physics_window_ok"][rows, j]
        parents = src["parent_id"]
        keys = tuple(
            d.SampleKey(
                str(parents[i]),
                0,
                f"{episode[i]}@{step[i]}",
                "observed",
                0,
                "D293_OSC",
                "world",
                (0, 1),
                "D293_fit/physical-v1",
            )
            for i in rows
        )
        t = _storage(len(rows), 1, h)
        obj = w["object_xyz_wxyz"][f]
        xyz = w["points_m"][f]
        valid = np.concatenate(
            (np.ones((len(rows), 1), bool), np.logical_and.accumulate(ok, axis=1)), 1
        )
        r = w["R_world"][f][:, :, 0]
        prop = p["prop18"][f]
        np.testing.assert_allclose(
            xyz[:, :, 0][valid], prop[:, :, 7:10][valid], atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            r[valid][:, :, :2].swapaxes(-1, -2).reshape(-1, 6),
            prop[:, :, 10:16][valid],
            atol=1e-6,
            rtol=0,
        )
        vo = w["object_v_origin_m_s"][f]
        omega = w["object_omega_world_rad_s"][f]
        tcp_w = w["tcp_omega_world_rad_s"][f]
        com = np.stack((xyz[:, :, 3], w["plate_com_m"][f]), 2)
        for i in range(len(rows)):
            end = int(valid[i].sum())
            env = (i, 0, slice(end), slice(5))
            objects = obj[i, :end]
            matrix = (
                Rotation.from_quat(objects[..., [4, 5, 6, 3]].reshape(-1, 4))
                .as_matrix()
                .reshape(end, 5, 3, 3)
            )
            _put(t.position, env, objects[..., :3])
            _put(t.rotation, env, matrix)
            _put(t.velocity, env, vo[i, :end])
            _put(t.omega, env, omega[i, :end])
            _put(t.position, (i, 0, slice(end), slice(16, 19)), xyz[i, :end, :3])
            _put(t.rotation, (i, 0, slice(end), 16), r[i, :end])
            _put(t.omega, (i, 0, slice(end), 16), tcp_w[i, :end])
            # Only these two object COM identities are independently certified.
            rel = (com[i, :end] - xyz[i, :end, :1]) @ r[i, :end]
            _put(t.relative, (i, 0, slice(end), slice(2)), rel)
            t.trajectory_family[i, [0, 1, 2, 3, 4, 16, 17, 18]] = TF.ORIGIN
        records = _records(keys, ("issued",), u[:, None], elapsed, ok[:, None], t)
        return (
            replace(
                records,
                events=replace(
                    _d293_events(folder, src, ix, ok), receipts=records.keys
                ),
            )
            if include_events
            else records
        )


@dataclass(frozen=True)
class _RootScene:
    """Geometry-only view accepted by Decoder.RootMatcher. No learned decoding."""

    keys: tuple[d.SampleKey, ...]
    geometry: d.GeometryOutput
    horizon: int = 0
    views: None = None


class G0Adapter:
    """Teacher-only H0 binding and inverse slot permutation. Never passed to F."""

    def __init__(self, *, reject_m: float | None = None):
        """Use Decoder's existing H0 assignment cost, optional distance gate in m."""
        config = d.DecoderConfig()
        self.geometry = d.GeometryReadout(config)
        self.matcher = d.RootMatcher(config, reject_m=reject_m)

    @torch.no_grad()
    def bind_root(self, root: StepRoot, h0: d.DecoderTargets) -> d.RootBinding:
        """Match [B,19] H0 identities only. Future errors cannot trigger reassignment."""
        frame = d.DecoderFrame(root.latent, root.state, root.snapshot.fixed, 0)
        scene = _RootScene(root.snapshot.keys, self.geometry(frame))
        binding = self.matcher(scene, h0)
        d._check_targets(scene, h0, binding)
        return binding

    @torch.no_grad()
    def assemble(
        self,
        binding: d.RootBinding,
        query: CommandBatch,
        records: PhysicalRecords,
        run: Run = Run.G0,
    ) -> PredictorTargets:
        """Map teacher bodies to slots once across [B,L,K]. Reject wrong roots and arms.

        Code arms also bind both axes of interval labels with this same H0 map.
        Physical-only arms discard all optional event evidence.
        """
        run = Run(run)
        if (
            binding.lineage != tuple(k.lineage for k in records.observed)
            or binding.root_ids != tuple(k.root for k in records.observed)
            or query.execution_order != records.query.execution_order
            or not torch.equal(query.u, records.query.u)
            or not torch.equal(query.dt_s, records.query.dt_s)
            or not torch.equal(query.known, records.query.known)
        ):
            raise ValueError("Wrong root, commands or execution order")
        t = records.boundary
        b, _l, _h = query.known.shape
        ids = binding.teacher_to_slot
        if (
            ids.shape != (b, 19)
            or ids.dtype != torch.long
            or (ids[:, :16] >= 16).any()
            or (ids < -1).any()
            or (ids[:, 16:] != torch.arange(16, 19, device=ids.device)).any()
            or not torch.equal(binding.matched, ids >= 0)
        ):
            raise ValueError("Invalid H0 binding")
        # Build slot -> teacher. -1 never indexes the last slot or overwrites
        # slot zero. Reject collisions before gathering both values and masks.
        mapping = ids[:, :, None] == torch.arange(19, device=ids.device)
        if (mapping.sum(1) > 1).any():
            raise ValueError("Duplicate teacher assignment")
        matched = mapping.any(1)
        inverse = mapping.long().argmax(1)
        row = torch.arange(b, device=ids.device)[:, None]

        def map_field(lab: d.Label) -> d.Label:
            """[B,L,K,J,...] in raw order -> model order. Unknown slots stay invalid."""
            j = lab.values.shape[3]

            def gather(x: Tensor) -> Tensor:
                """Gather the body axis only. Validity may have fewer trailing axes."""
                idx = inverse[:, :j].reshape(b, 1, 1, j, *([1] * (x.ndim - 4)))
                return x.gather(3, idx.expand_as(x))

            valid = gather(lab.valid) & matched[:, :j].reshape(
                b, 1, 1, j, *([1] * (lab.valid.ndim - 4))
            )
            values = gather(lab.values)
            return d.Label(
                values.masked_fill(
                    ~valid.reshape(*valid.shape, *([1] * (values.ndim - valid.ndim))), 0
                ),
                valid,
            )

        rotation = t.rotation
        if binding.symmetry is not None:
            # A right-acting local symmetry is applied once. World points
            # stay fixed and are only permuted by the known correspondence.
            rotation = d.Label(
                rotation.values @ binding.symmetry[:, None, None], rotation.valid
            )
        anchors = t.points
        fingers = t.finger_points
        gap = t.finger_gap
        perm = binding.anchor_indices
        if perm is not None:
            if (
                perm.shape != (b, 19, 6)
                or perm.dtype != torch.long
                or (perm < -1).any()
                or (perm >= 6).any()
            ):
                raise ValueError("Invalid material point binding")
            # Model anchor -> teacher anchor. Invert the two signed tip IDs
            # per root, before gathering across siblings. Never turn -1 into a tip.
            used = perm[..., None] == torch.arange(6, device=ids.device)
            if (used.sum(-2) > 1).any():
                raise ValueError("Duplicate material point correspondence")
            match = (perm[:, 17:19] == fingers[..., None]) & (fingers[..., None] >= 0)
            fingers = match.long().argmax(-1).masked_fill(~match.any(-1), -1)
            gap = d.Label(
                gap.values, gap.valid & (fingers >= 0).all(1)[:, None, None, None]
            )
            index = perm.clamp_min(0)[:, None, None, :, :, None].expand_as(
                anchors.values
            )
            anchors = d.Label(
                anchors.values.gather(4, index),
                anchors.valid.gather(4, index) & (perm[:, None, None, :, :, None] >= 0),
            )
        family = t.trajectory_family[row, inverse].masked_fill(~matched, TF.UNAVAILABLE)
        # If H0 establishes no material identity for a body, freeze the
        # fallback now. Never choose a different family by inspecting h>0.
        if perm is not None:
            no_anchor = (perm[row, inverse] < 0).all(-1)
            fallback = torch.where(
                t.position_is_com[row, inverse], int(TF.CENTER_OF_MASS), int(TF.ORIGIN)
            )
            family = torch.where(
                (family == TF.MATERIAL_POINT) & no_anchor, fallback, family
            )
        bound = BoundaryTargets(
            map_field(t.position),
            map_field(rotation),
            map_field(t.velocity),
            map_field(t.omega),
            t.position_is_com[row, inverse],
            t.velocity_is_com[row, inverse],
            map_field(anchors),
            map_field(t.relative),
            gap,
            family,
            fingers,
        )
        events = None
        if run.code:
            events = records.events
            if events is None:
                raise ValueError("Read records with include_events=True for Code runs")
            if events.receipts is not None and events.receipts != records.keys:
                raise ValueError("Code source receipts do not match physical records")
            events.validate(records.observed[0].interface, tuple(records.prefix.shape))
            if events.edges is not None:
                # map_field binds source i only. Bind target j independently,
                # excluding both unmatched endpoints, including slot-zero padding.
                edge = map_field(events.edges)
                idx = inverse[:, None, None, None, :, None].expand_as(edge.values)
                valid = (
                    edge.valid.gather(4, idx) & matched[:, None, None, None, :, None]
                )
                mapped = d.Label(
                    edge.values.gather(4, idx).masked_fill(~valid, 0), valid
                )
                events = replace(events, edges=mapped, dual=map_field(events.dual))
        return PredictorTargets(
            records.keys, binding, records.prefix, bound, events=events
        )


@dataclass(frozen=True)
class D293FingerCalibration:
    """Optional fixed observation transform, fitted separately from Predictor.

    Only H0 finger origins change. Controller, pose orientation, appearance and
    C_r are unchanged. No query-specific target or future state is consumed.
    """

    slope: Tensor  # [2,3] local finger translation per metre of signed joint q
    offset_m: Tensor  # [2,3] TCP-local origins at q=0, metres
    parents: frozenset[str]  # Calibration ancestors, never overlap scored roots

    @classmethod
    def fit(cls, folder: Path, parents: frozenset[str]) -> D293FingerCalibration:
        """Fit local finger origins = q * slope + offset on explicit fit H0 rows only."""
        if folder.resolve().name != "D293_fit" or not parents:
            raise ValueError(
                "Only a declared D293_fit calibration partition is allowed"
            )
        with (
            np.load(folder / "transitions.npz", allow_pickle=False) as src,
            np.load(folder / "world.npz", allow_pickle=False) as world,
            np.load(folder / "proprio.npz", allow_pickle=False) as p,
        ):
            take = np.isin(src["parent_id"].astype(str), list(parents)) & (
                src["step"] == 0
            )
            frames = src["frame"][take]
            if (
                set(src["parent_id"][take].astype(str)) != parents
                or not world["valid"][frames].all()
            ):
                raise ValueError("Invalid or incomplete calibration manifest")
            q = p["prop18"][frames, 16:18]
            xyz = world["points_m"][frames, :3]
            local = (xyz[:, 1:] - xyz[:, :1]) @ world["R_world"][frames, 0]
            coefficients = []
            for side in range(2):
                x = np.stack((q[:, side], np.ones(len(q))), 1)
                beta, _, rank, _ = np.linalg.lstsq(x, local[:, side], rcond=None)
                if rank != 2 or not np.allclose(
                    x @ beta, local[:, side], rtol=0, atol=1e-6
                ):
                    raise ValueError(
                        "Unidentifiable finger slide or inconsistent TCP convention"
                    )
                coefficients.append(beta)
        a = torch.tensor(np.stack(coefficients), dtype=torch.float32)
        return cls(a[:, 0], a[:, 1], parents)

    def apply(self, root: StepRoot) -> StepRoot:
        """Use only observed TCP R,o and signed q[7:9]. Return a new canonical root."""
        s = root.state
        if (
            root.latent.interface != "D293_OSC"
            or not s.controller_observed[:, 7:9].all()
            or not root.rotation_ok[:, 16].all()
            or any(k.parent in self.parents for k in root.snapshot.keys)
        ):
            raise ValueError("Missing TCP/joint evidence or calibration overlap")
        q = s.controller[:, 7:9, None]
        local = q * self.slope.to(q) + self.offset_m.to(q)
        tips = s.origin_ref[:, 16:17] + local @ s.rotation_ref_from_body[
            :, 16
        ].transpose(-1, -2)
        state = replace(s, origin_ref=torch.cat((s.origin_ref[:, :17], tips), 1))
        result = replace(root, state=state)
        return replace(result, latent=replace(root.latent, values=result.canonical()))
