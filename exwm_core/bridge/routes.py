"""Native fit input paths. Teacher bytes never reach the student observation window."""

import json
from dataclasses import fields, replace
from functools import lru_cache

import numpy as np
import torch

from ..model import encoder as E
from ..model.decoder import ViewLayout
from ..model.predictor import StepRoot
from ..model.predictor_data import D293FingerCalibration
from .manifest import BATCH, TRANSFER, checked, require


def move(window, device):
    """Copy an observation window to device without converting masks or integer pixels into floats."""

    def to(x):
        """Move tensor fields of one camera or robot dataclass while retaining metadata."""
        return replace(
            x,
            **{
                a.name: getattr(x, a.name).to(device)
                for a in fields(x)
                if torch.is_tensor(getattr(x, a.name))
            },
        )

    return E.ObservationWindow(to(window.cameras), to(window.robot))


class D293:
    """Public keys below are original batch row IDs, checked *before* all gathers."""

    def __init__(self):
        """Verify the transfer and extract fit rows only. Check prefix continuity, parent identity and subsequent command history."""
        checked(TRANSFER / "batch.npz", BATCH)
        checked(
            TRANSFER / "stage_receipt.json",
            "af4ab6f31117a23c12a78fe4b0719066569ef02a68c8325116ef6ca5f08872fd",
        )
        self.receipt = json.loads((TRANSFER / "stage_receipt.json").read_text())
        with np.load(TRANSFER / "batch.npz", allow_pickle=False) as z:
            fit = self.rows = np.flatnonzero(z["split"] == 0)
            self.data = {
                k: z[k][fit]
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
                    "xyz",
                    "rotation",
                    "palm",
                    "route",
                )
            }
            self.tool = D293FingerCalibration(
                torch.from_numpy(z["slope"]),
                torch.from_numpy(z["offset"]),
                frozenset(self.receipt["calibration"]),
            )
        d = self.data
        require(
            len(fit) == 15392
            and len(set(d["ancestor"])) == 100
            and d["physical"].sum() == 11324,
            "D293 fit",
        )
        require(
            np.array_equal(d["mask"], np.isfinite(d["commands"]).all(-1))
            and not (d["mask"][:, 1:] & ~d["mask"][:, :-1]).any(),
            "expert prefix",
        )
        for h in range(8):
            idx = np.flatnonzero(d["post"][:, h] >= 0)
            j = self.indices(d["post"][idx, h])
            require(
                np.array_equal(d["ancestor"][idx], d["ancestor"][j])
                and np.array_equal(d["source"][idx] + h + 1, d["source"][j])
                and np.array_equal(d["past"][j, -1], d["commands"][idx, h]),
                "future identity",
            )
        self.tool_device = None
        self.checked_shards = set()

    def indices(self, rows):
        """Translate original row IDs [B] to compact signed fit indices [B]. Reject any missing key."""
        i = np.searchsorted(self.rows, rows)
        require(
            np.all(i < len(self.rows)) and np.array_equal(self.rows[i], rows),
            "not a D293 fit row",
        )
        return i

    @lru_cache(12)  # noqa: B019 - one signed bank per training process
    def _shard(self, j):
        """Read a verified delta-coded RGB shard and reconstruct the original uint8 values by cumulative sum."""
        name = self.receipt["shards"][j]
        if j not in self.checked_shards:
            checked(TRANSFER / name, self.receipt["inputs"][name])
            self.checked_shards.add(j)
        with np.load(TRANSFER / name, allow_pickle=False) as x:
            v = x["delta"]
        np.cumsum(v, axis=0, dtype=np.uint8, out=v)
        return v

    def window(self, rows, device="cpu"):
        """Build two-camera RGB [B,4,2,3,96,96], robot state [B,17,18] and issued history [B,16,7] at time zero."""
        i = self.indices(rows)
        d = self.data
        frame = d["frame"][i]
        rgb = np.empty((*frame.shape, 2, 3, 96, 96), np.uint8)
        for j in np.unique(frame // 2048):
            take = (frame // 2048) == j
            rgb[take] = self._shard(int(j))[frame[take] % 2048]
        q = torch.from_numpy(d["prop"][i])
        u = torch.from_numpy(d["past"][i])
        t = 0.05 * torch.arange(-16, 1, dtype=q.dtype).expand(len(i), -1)
        ok = torch.ones(len(i), 4, 2, dtype=torch.bool)
        cams = E.CameraHistory(
            "world",
            torch.from_numpy(rgb),
            t[:, [0, 10, 14, 16], None].expand_as(ok),
            ok,
            ~ok,
            q.new_zeros(2, 3, 3),
            q.new_zeros(2, 4, 4),
        )
        robot = E.RobotHistory(
            "D293_OSC",
            "world",
            q,
            torch.ones_like(q, dtype=torch.bool),
            t,
            u,
            torch.ones_like(u, dtype=torch.bool),
        )
        return move(E.ObservationWindow(cams, robot), device)

    def calibrate(self, root):
        """Apply the fit-only finger transformation to a StepRoot while retaining every observation identity."""
        dev = root.latent.values.device
        return D293FingerCalibration(
            self.tool.slope.to(dev), self.tool.offset_m.to(dev), self.tool.parents
        ).apply(root)


def observed(net, w, keys, support=(), calibration=None, decode=True):
    """Exactly one compiler call. Observation keys have no post-action fields."""
    value = net.encode(w, support)
    if decode:
        layout = (
            ViewLayout((0, 1), 96, 96) if calibration is None else calibration.layout
        )
        scene = net.decoder(
            value.latent,
            compiler=net.compiler,
            keys=keys,
            views=layout,
            calibration=calibration,
        ).scene
        root = StepRoot.from_scene(value.latent, scene)
    else:
        scene = None
        root = StepRoot.compile(value.latent, net.compiler, keys)
    return value, root, scene
