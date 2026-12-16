"""Verify portable loading against native signing without exporting any dataset to disk.
Redirect only file transport to compressed in-memory bytes. All digests are checked.
"""

import hashlib
import io
import json
import os
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from exwm_core.bridge.manifest import require
from exwm_joint import fitpack as pack
from exwm_joint.data import Fit


def run():
    """Rebuild the fit transport in memory, compare clocks and tensor values and optionally run the real frontend."""
    fit = Fit(os.environ["EXWM_PHYSICAL"])
    blobs = {}
    base = Path("virtual-signed-fit")

    def capture(path, value):
        """Keep compressed NPZ bytes in memory without publishing a training file."""
        if path.suffix == ".npz":
            blobs[path.name] = zlib.compress(value, 1)

    def check(path, h):
        """Check a virtual file against the same digest used by the disk reader."""
        require(
            hashlib.sha256(zlib.decompress(blobs[path.name])).hexdigest() == h,
            "virtual digest mismatch",
        )

    source = pack.arrays

    def load(path):
        """Decompress one virtual file into a dictionary of typed arrays."""
        return source(io.BytesIO(zlib.decompress(blobs[path.name])))

    with (
        patch.object(pack, "publish", capture),
        patch.object(Path, "mkdir", return_value=None),
    ):
        meta = pack.build(fit, base)
    require(meta == json.loads(pack.CONTRACT.read_text()), "manifest drift")
    examples = []
    with patch.object(pack, "checked", check), patch.object(pack, "arrays", load):
        other = pack.PortableFit(base)
        for i in (0, 3):
            h, k = fit.draw(71, i, 16)
            require(np.array_equal(other.draw(71, i, 16)[1], k), "schedule mismatch")
            a, b = fit.records(h, k), other.records(h, k)
            require(a.keys == b.keys, "keys changed")
            a, b = pack.pack_physical(k, a), pack.pack_physical(k, b)
            require(
                all(np.array_equal(v, b[j], equal_nan=True) for j, v in a.items()),
                "rematerialized labels changed",
            )
            k = fit.pools[h][:1]
            for r in (fit.prev[k], k, fit.bank.indices(fit.d["post"][k, h - 1])):
                w = fit.bank.window(fit.bank.rows[r])
                x = other.bank.window(other.bank.rows[r])
                require(
                    torch.equal(w.cameras.rgb, x.cameras.rgb)
                    and torch.equal(w.robot.actions, x.robot.actions)
                    and torch.equal(w.robot.state, x.robot.state),
                    "window changed",
                )
            examples.append({"h": h, "labels_compared": 16, "rgb_histories": 3})
        if os.getenv("EXWM_CHECK_PORTABLE") == "1":
            from check_portable import run as probe

            probe_result = probe(other, Path(os.environ["EXWM_TEXT"]))
        else:
            probe_result = None
    print(
        json.dumps(
            {
                "scope": "in-memory private pack roundtrip",
                "cpu_check": probe_result,
                "file_count": len(blobs),
                "uncompressed_file_bytes": sum(
                    v["bytes"] for v in meta["files"].values()
                ),
                "verified": meta["stats"],
                "portable_reader_comparison": examples,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
