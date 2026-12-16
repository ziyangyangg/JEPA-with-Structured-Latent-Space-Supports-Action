"""Fit-only TJ3 adapter for identical physical starts across all four arms.

The release supplies TCP *world* slopes for a subset of commanded translations.
No mask is borrowed from another field. Read only the nominal and signed B
axes, never A, repeat, audit combinations, continuations or held directions.
Supervision is assembled in RAM. Neither the catalog nor a label is rewritten.

B roots, L=13 branches, H<=8 executed ticks, K=H+1 boundaries, D sparse rows.
Physical labels and H0 geometry are separate from the four-frame observation.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import decoder as d
from .encoder import CameraHistory, ObservationWindow, RobotHistory
from .predictor import StepRoot
from .predictor_data import G0Adapter, PhysicalRecords, _put, _records, _storage
from .predictor_supervision import (
    HandDirections,
    HandProtocol,
    PredictorTargets,
    TrajectoryFamily,
)
from .predictor_v9 import Run

# Pinned for this experiment. No dependency on the moving "current" pointer.
BASE = Path(__file__).resolve().parents[2]
CATALOG = BASE / "EXWM_五类监督数据/版本/v0005"
CATALOG_SHA = "a373e13eead598ae5e7a7777b9ad670a46e5b16fd06733108529445b3a306fc3"
PILOT = BASE / "trajectory+jacobian/pilot_TJ3"
BRANCHES = (0, *range(18, 30))
AXES = ("ax", "ay", "az")
OBJECT_ORDER = [
    0,
    4,
    1,
    2,
    3,
]  # simulator free joints -> bowl, plate, three other entities


def _check(condition, message: str) -> None:
    """Fail closed even under python -O. Do not silently prune a bad teacher."""
    if not np.all(condition):
        raise ValueError(message)


def _module(path: str, expected: str):
    """Load one pinned standalone release reader without changing sys.path."""
    file = PILOT / path
    _check(
        hashlib.sha256(file.read_bytes()).hexdigest() == expected, "TJ3 reader changed"
    )
    spec = importlib.util.spec_from_file_location("exwm_g1_" + file.stem, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class DirectionRow:
    """One H0 key, one translation axis and one accepted measurement boundary."""

    batch: int  # root within the current [B,L] bucket, never a model input
    axis: int  # 0,1,2 in native dimensionless OSC coordinates
    h: int  # 1 or 2, source tick always zero
    dose: float  # small positive *command*, not a distance
    delta_m: np.ndarray  # [3] FP64 Y(+a)-Y(-a) in world metres
    valid: np.ndarray  # [3] signed coordinate permission
    slope_gap: float  # dimensionless discrepancy between the two physical scales

    @property
    def slots(self) -> tuple[int, ...]:
        """Branch offsets ordered nominal, -a, +a, -2a, +2a."""
        start = 1 + 4 * self.axis
        return (0, start + 1, start, start + 3, start + 2)


def qualify(row: dict, batch: int, runs: list, meta: list) -> DirectionRow | None:
    """Independently recheck one signed train row on its five actual executions.

    The source release certifies nominal repetition, noise support, full-state
    restoration, 500 Hz execution and contact signatures. Its audit-only repeat
    and hidden raw packets are never fit inputs. Recheck all observable gates
    and both amplitudes in FP64 before a single cast to the network dtype.
    """
    name = row["output_block"]
    _check(
        name in ("tcp", "bowl_com")
        and row["output_kind"] == "readout"
        and row["quantity"] == "Ju_traj_w"
        and row["unit"] == "m"
        and row["input_unit"] == "command"
        and row["family"] == "B"
        and row["direction"] in AXES
        and row["source_j"] == 0
        and row["h"] in (1, 2)
        and row["role"] == "fit"
        and row["train_valid"]
        and row["vector_qualified"]
        and row["conservative_smooth"]
        and row["nominal"] == 0
        and row["repeat"] == 1,
        "Not a signed TJ3 smooth action direction",
    )
    axis = AXES.index(row["direction"])
    h = row["h"]
    dose = float(row["small_e"])
    n = float(row["n"])  # source max(repeat noise, instrument resolution) in m
    _check(
        dose == 0.02 and np.isfinite(n) and n > 0,
        "Unexpected TJ3 noise or command dose",
    )
    ids = [0] + [
        row[k] for k in ("small_minus", "small_plus", "large_minus", "large_plus")
    ]
    _check(
        ids == [0, *[18 + 4 * axis + j for j in (1, 0, 3, 2)]],
        "Wrong physical branch order",
    )
    sel = [BRANCHES.index(i) for i in ids]
    nominal = runs[0][0]["u"][:h]
    responses = []
    for slot, mult in zip(sel, (0, -1, 1, -2, 2), strict=True):
        r = meta[slot]
        x, y = runs[slot]
        _check(
            int(r["parent"]) == row["parent"]
            and r["phase"] == row["phase"]
            and int(r["branch"]) == BRANCHES[slot]
            and r["snapshot_sha"] == meta[0]["snapshot_sha"]
            and r["packet_sha"] == meta[0]["packet_sha"]
            and all(x[k].tobytes() == runs[0][0][k].tobytes() for k in x if k != "u"),
            "Wrong physical parent, snapshot or controller memory",
        )
        if mult:
            _check(
                r["direction"] == row["direction"]
                and r["family"] == "B"
                and int(r["sign"]) == np.sign(mult)
                and float(r["scale"]) == abs(mult) * dose,
                "Wrong signed command metadata",
            )
        u = x["u"][:h].copy()
        observed = u[0, axis] - nominal[0, axis]
        u[0, axis] = nominal[0, axis]
        _check(
            abs(observed - mult * dose) < 1e-12 and u.tobytes() == nominal.tobytes(),
            "Wrong actuation, jaw, sign or suffix bytes",
        )
        _check(
            all(
                y[k][:h].all()
                for k in (
                    "physical_prefix_ok",
                    "unsaturated_prefix_ok",
                    "same_mode_as_nominal",
                )
            )
            and not y["torque_saturated"][:h].any()
            and all(
                np.array_equal(y[k][:h], runs[0][1][k][:h])
                for k in ("sub_touch", "terminal", "boundary_touch")
            ),
            "Censoring, saturation or physical mode mismatch",
        )
        responses.append(
            y["points_world_m"][h - 1, 0] if name == "tcp" else y["com_m"][h - 1, 0]
        )
    # Five [3] world coordinates in metres. Sensitivity is in m per
    # normalized OSC command, never m per target metre or per simulator tick.
    y0, sm, sp, lm, lp = np.asarray(responses, dtype=np.float64)
    small, big = sp - sm, lp - lm
    g1, g2 = small / (2 * dose), big / (4 * dose)
    _check(
        np.allclose(g1, row["jvp_small"], rtol=1e-9, atol=1e-12),
        "Wrong signed physical JVP",
    )

    def gates(norm):
        """Vector and coordinate checks, retaining the release's stricter mask."""

        def relative(a, b, floor):
            return norm(a - b) / np.maximum(np.maximum(norm(a), norm(b)), floor)

        gap = relative(g1, g2, n / dose)
        ok = (
            (norm(small) > 5 * n)
            & (norm(big) > 5 * n)
            & (relative(sp - y0, y0 - sm, n) <= 0.20)
            & (relative(lp - y0, y0 - lm, n) <= 0.20)
            & (gap <= 0.20)
            & (norm(g1 - g2) / np.maximum(norm(g2), n / (2 * dose)) <= 0.20)
        )
        return ok, gap

    ok, gap = gates(np.linalg.norm)
    valid = np.asarray(row["coordinate_qualified"], bool)
    _check(valid.shape == (3,), "Invalid signed coordinate mask")
    valid = valid & gates(np.abs)[0]
    if not ok or not valid.any():
        return None
    return DirectionRow(batch, axis, h, dose, small.copy(), valid, float(gap))


@dataclass(frozen=True)
class TJ3Batch:
    """Independent API for observation, shared physics and sparse J witnesses."""

    records: PhysicalRecords
    window: ObservationWindow
    tcp: tuple[DirectionRow, ...]
    objects: tuple[DirectionRow, ...]  # bowl COM for evaluation only, never part of LJ

    def bind(
        self, root: StepRoot, run: Run = Run.G1
    ) -> tuple[StepRoot, PredictorTargets]:
        """Make matched physical starts for all arms, retaining only authorized J.

        root is the compiled, hand-calibrated H0 for these same observations.
        The adapter sees teachers, the transition only gets the returned root
        and records.query. An empty TCP set requires a physical-only update.
        """
        # A GC1 optimizer update may mix TJ3 and separately signed D293
        # buckets. TJ3 itself never supplies events, even on a Code arm.
        physical_run = Run.G1 if Run(run).jacobian else Run.G0
        rec = self.records
        if root.snapshot.keys != rec.observed:
            raise ValueError("Wrong TJ3 observation or H0 ordering")
        adapter = G0Adapter()
        binding = adapter.bind_root(root, rec.h0())
        if not binding.matched[:, :5].all():
            raise ValueError("All five physical H0 body identities are required")
        targets = adapter.assemble(binding, rec.query, rec, physical_run)
        if Run(run).jacobian and self.tcp:
            directions = self.directions().to(rec.query.u.device)
            directions.check_receipts(targets, rec.query)
            targets = replace(targets, directions=directions)
        return physical_start(root, targets), targets

    def directions(self) -> HandDirections:
        """Pack signed TCP coordinates only. Missing finger and lever targets stay absent."""
        rows = self.tcp
        if not rows:
            raise ValueError(
                "No eligible TCP directions. Schedule a physical-only batch"
            )
        n = len(rows)
        receipts = tuple(
            tuple(
                self.records.keys[r.h - 1][r.batch * len(BRANCHES) + j] for j in r.slots
            )
            for r in rows
        )
        values = torch.full((n, 9), float("nan"))
        valid = torch.zeros(n, 9, dtype=torch.bool)
        valid[:, :3] = torch.from_numpy(np.stack([r.valid for r in rows]))
        values[:, :3] = (
            torch.from_numpy(np.stack([r.delta_m for r in rows]))
            .float()
            .masked_fill(~valid[:, :3], float("nan"))
        )
        return HandDirections(
            HandProtocol.ORIGIN9,
            receipts,
            torch.tensor([r.batch * len(BRANCHES) for r in rows]),
            torch.tensor([r.h for r in rows]),
            torch.eye(6)[[r.axis for r in rows]],
            torch.tensor([r.dose for r in rows], dtype=torch.float32),
            d.Label(values, valid),
            None,
        )


class TJ3Pilot:
    """Only signed original fit projection v0005. No discovery of private splits."""

    def __init__(self):
        """Validate the pinned family route and load the release's hash-checking reader."""
        import pyarrow.parquet as pq

        manifest = (CATALOG / "清单.json").read_bytes()
        _check(
            hashlib.sha256(manifest).hexdigest() == CATALOG_SHA,
            "TJ3 catalog revision mismatch",
        )
        pins = json.loads(manifest)["files"]
        for family in ("02_Trajectory监督", "03_Jacobian监督"):
            key = family + "/仿真/TJ3/原签发/目录.parquet"
            _check(
                hashlib.sha256((CATALOG / key).read_bytes()).hexdigest() == pins[key],
                "Invalid source catalog",
            )
            entries = pq.read_table(CATALOG / key).to_pylist()
            _check(
                any(
                    e["version"] == "pilot_TJ3"
                    and e["source"] == "TJ3"
                    and e["split"] == "fit"
                    and e["view"] == "授权"
                    for e in entries
                ),
                "Missing TJ3 source permission",
            )
        reader = _module(
            "reader.py",
            "49b86f1f67f9c7acc75fed474fb6e6c034aa030d3a4dcc89b02b0fe17d1709be",
        )
        self.source = reader.PhysicsPilot()
        self.view = _module(
            "visual/view.py",
            "136ddb38c614700fd8d862b0d120c703043c12c70c6ea5b7bac6eb515d16f8e2",
        )
        reader.verify(
            self.view.HERE, ["verified/index.json", "verified/rejected_pixels.npz"]
        )
        self.reader = reader
        self.rows = {}
        for r in self.source.table.to_pylist():
            if (
                r["family"] == "B"
                and r["output_kind"] == "readout"
                and r["output_block"] in ("tcp", "bowl_com")
                and r["h"] in (1, 2)
            ):
                k = (r["parent"], r["direction"], r["h"], r["output_block"])
                _check(k not in self.rows, "Duplicate TJ3 directional teacher")
                self.rows[k] = r

    def read(self, parents: tuple[int, ...], *, h: int = 2) -> TJ3Batch:
        """Read 13 common branches per fit parent, with H supplied by the caller.

        No held execution, bad prefix or post-terminal padding is accepted.
        The teacher-facing environment order is determined from free joint
        layout and checked against the signed object_pose at every future tick.
        """
        _check(
            parents
            and len(set(parents)) == len(parents)
            and all(p in self.source.parents for p in parents)
            and type(h) is int
            and 1 <= h <= 8,
            "Expected distinct TJ3 fit parents and H1..8",
        )
        b, l = len(parents), len(BRANCHES)
        # Teacher layout [B,13,H+1,19,...] includes H0. It is remapped
        # exactly once to matched slots in bind(). The issued plan has H ticks,
        # OSC translation/rotation followed by a discrete jaw at index 6.
        # Keep FP64 until raw dose checks; dt is integer nanoseconds.
        t = _storage(b, l, h)
        u = np.empty((b, l, h, 7), np.float64)
        dt = np.empty((b, l, h), np.int64)
        histories, keys = [], []
        directions = {"tcp": [], "bowl_com": []}
        for i, p in enumerate(parents):
            self.reader.verify(self.view.HERE, ["view.py", f"verified/history/{p}.npz"])
            obs = self.view.history(p)
            histories.append(obs)
            meta = [self.source.entries[self.source.index[p, k]] for k in BRANCHES]
            runs = [self.source.query(p, k, h) for k in BRANCHES]
            snap = meta[0]["snapshot_sha"]
            _check(
                len(snap) == 64 and meta[0]["phase"] in ("push", "close", "place"),
                "Missing root identity",
            )
            keys.append(
                d.SampleKey(
                    str(p),
                    0,
                    f"TJ3/{p}/{snap}",
                    "observed",
                    0,
                    "D293_OSC",
                    "world",
                    (0, 1),
                    "TJ3/" + self.reader.PINS["physical_view"],
                )
            )
            # prop18 is observed at H0. qpos/qvel are a separate physical
            # start for this diagnostic. No goal or future state enters RGB.
            prop = obs["prop18"][-1]
            x0 = runs[0][0]
            np.testing.assert_allclose(
                x0["qpos"][:9], np.r_[prop[:7], prop[16:]], rtol=0, atol=1e-7
            )
            for j, ((x, y), r) in enumerate(zip(runs, meta, strict=True)):
                _check(
                    r["snapshot_sha"] == snap
                    and r["packet_sha"] == meta[0]["packet_sha"]
                    and int(r["parent"]) == p
                    and int(r["branch"]) == BRANCHES[j]
                    and all(x[k].tobytes() == x0[k].tobytes() for k in x if k != "u")
                    and y["physical_prefix_ok"].all(),
                    "Misaligned executed siblings",
                )
                u[i, j] = x["u"]
                times = np.r_[obs["frame_time_s"][-1], y["t1_s"]]
                dt[i, j] = np.diff(np.rint(times * 1e9).astype(np.int64))
                q = np.vstack((x["qpos"], y["qpos"]))
                dq = np.vstack((x["qvel"], y["qvel"]))
                # First nine generalized coordinates are the robot. Each
                # environment free joint is world xyz + wxyz in qpos, world
                # linear m/s + body angular rad/s in qvel. These are body
                # origins, not mass centres. Shape after selection [H+1,5,*].
                poses = q[:, 9:44].reshape(h + 1, 5, 7)[:, OBJECT_ORDER]
                v = dq[:, 9:39].reshape(h + 1, 5, 6)[:, OBJECT_ORDER]
                rot = (
                    Rotation.from_quat(poses[..., [4, 5, 6, 3]].reshape(-1, 4))
                    .as_matrix()
                    .reshape(h + 1, 5, 3, 3)
                )
                omega = (rot @ v[..., 3:, None]).squeeze(
                    -1
                )  # local angular velocity -> world rad/s
                for measured, verified in (
                    (poses[1:], y["object_pose"]),
                    (v[1:, :, :3], y["v_object"]),
                    (omega[1:], y["omega_object"]),
                ):
                    np.testing.assert_allclose(measured, verified, atol=1e-8, rtol=0)
                env = (i, j, slice(None), slice(5))
                for dest, a in (
                    (t.position, poses[..., :3]),
                    (t.rotation, rot),
                    (t.velocity, v[..., :3]),
                    (t.omega, omega),
                ):
                    _put(dest, env, a)
                _put(t.position, (i, j, 0, 16), prop[7:10])
                _put(
                    t.position,
                    (i, j, slice(1, None), slice(16, 19)),
                    y["points_world_m"][:, :3],
                )
                _put(t.rotation, (i, j, slice(1, None), 16), y["rotation_world"][:, 0])
                # No H0 finger-pad positions in physical_view. Do not use a
                # projected model estimate as a teacher of its own motion.
                t.trajectory_family[i, [0, 1, 2, 3, 4, 16]] = TrajectoryFamily.ORIGIN
            for key, row in self.rows.items():
                if key[0] == p and row["h"] <= h:
                    accepted = qualify(row, i, runs, meta)
                    if accepted is not None:
                        directions[row["output_block"]].append(accepted)
        records = _records(
            tuple(keys), tuple(map(str, BRANCHES)), u, dt, np.ones_like(dt, bool), t
        )
        return TJ3Batch(
            records,
            _history(histories),
            tuple(directions["tcp"]),
            tuple(directions["bowl_com"]),
        )


def _history(rows: list[dict]) -> ObservationWindow:
    """Four 20 Hz RGB-D anchors [B,4,2,3,96,96] and prop18. No issued history in TJ3."""

    def stack(name):
        return torch.from_numpy(np.stack([x[name] for x in rows]))

    # RGB uint8 [B,4,2,3,96,96]. Depth and independent per-pixel
    # observability [B,4,2,1,96,96]. Intrinsics broadcast over history,
    # extrinsics map camera coordinates to world at each exposure.
    b = len(rows)
    t = stack("frame_time_s")
    t = (t - t[:, -1:]).float()
    frames = torch.ones(b, 4, 2, dtype=torch.bool)
    cameras = CameraHistory(
        "world",
        stack("rgb"),
        t[..., None].expand(-1, -1, 2),
        frames,
        frames.clone(),
        stack("K").float()[:, None],
        stack("T_world_camera").float(),
        stack("depth_m").float().unsqueeze(3),
        stack("depth_valid").bool().unsqueeze(3),
    )
    # [B,4,18] arm q[0:7], observed world TCP xyz[7:10], rotation
    # columns[10:16] and signed finger joints[16:18]. TJ3 supplies no
    # past actions here: [B,3,7] all-false masks, not observed idle commands.
    prop = stack("prop18").float()
    absent = torch.zeros(b, 3, 7)
    robot = RobotHistory(
        "D293_OSC",
        "world",
        prop,
        torch.ones_like(prop, dtype=torch.bool),
        t,
        absent,
        absent.bool(),
    )
    return ObservationWindow(cameras, robot)


def physical_start(root: StepRoot, y: PredictorTargets) -> StepRoot:
    """Offline TJ3 physical-state arm only. Use matched H0 initial conditions.

    Supply actual object o,R,v,w in the already frozen H0 binding, never
    future teacher states. Missing slots and all estimated latent features
    are preserved. Encoder TCP and calibrated hand come from observed prop18.
    No action, event, derivative, data identity or future mask enters F.
    """
    if (
        root.latent.interface != "D293_OSC"
        or any(not k.source_version.startswith("TJ3/") for k in root.snapshot.keys)
        or y.binding.lineage != tuple(k.lineage for k in root.snapshot.keys)
    ):
        raise ValueError("Physical start must match TJ3 H0")

    def field(current, lab):
        known = lab.valid[:, 0, 0, :16]
        observed = lab.values[:, 0, 0, :16].detach()
        mask = known.reshape(*known.shape, *([1] * (observed.ndim - known.ndim)))
        return torch.cat(
            (torch.where(mask, observed, current[:, :16]), current[:, 16:]), 1
        )

    s = root.state
    t = y.boundary
    x = replace(
        s,
        origin_ref=field(s.origin_ref, t.position),
        rotation_ref_from_body=field(s.rotation_ref_from_body, t.rotation),
        velocity_ref=field(s.velocity_ref, t.velocity),
        omega_ref=field(s.omega_ref, t.omega),
    )
    r = replace(root, state=x)
    return replace(r, latent=replace(root.latent, values=r.canonical()))
