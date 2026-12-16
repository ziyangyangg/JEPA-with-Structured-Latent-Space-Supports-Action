"""Read-only B11/B12 action targets for an existing, separately authorized H0.

The signed package provides no RGB, language, reward or rollout permission.
Use the original observation reader for H0. Branch identity, phase, row IDs
and ancestry stay on the CPU side and never become model inputs.
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
import torch

from .decoder import SampleKey
from .world_action_loss import FlowTargets


class D293Experts:
    """Index the approved v1 projection once per worker. No extraction to disk.

    The caller supplies a nonempty set of fit parents AFTER the parent split.
    Read the same seven target columns and within-route prefix as read.expert.
    Keep the lookup on CPU, and use prepare_flow to transfer a compact batch.
    """

    SHA256 = "2f8ab1acfe263bf2875a6392a633d9cb16e7892860356935084277d695df1e6c"

    def __init__(self, archive: Path, *, parents: frozenset[str]):
        import pyarrow.parquet as pq

        if not parents:
            raise ValueError("Explicit fit parents required")
        raw = Path(archive).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.SHA256:
            raise ValueError("Unexpected D293 expert projection revision")
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as src:

            def read(name):
                return io.BytesIO(src.extractfile("01_d293_expert_v1/" + name).read())

            def rows(name):
                return pq.ParquetFile(read(name)).read(use_threads=False).to_pylist()

            with np.load(read("bc.npz"), allow_pickle=False) as values:
                self.commands = values["target"].astype(np.float32)
            index = rows("grouping_only.parquet")
            valid = rows("valid.parquet")
        self.rows = {}
        if self.commands.shape != (len(index), 7):
            raise ValueError("Broken expert index")
        for i, (r, v) in enumerate(zip(index, valid, strict=True)):
            if r["ancestor"] not in parents:
                continue
            key = (r["ancestor"], f"{r['episode']}@{r['step']}")
            if key in self.rows or r["route"] not in ("B11", "B12"):
                raise ValueError("Duplicate or ineligible D293 sample")
            self.rows[key] = (i, v["expert_prefix"])
        if {key[0] for key in self.rows} != set(parents):
            raise ValueError("Parent outside the pinned B11/B12 archive")

    def targets(self, keys: tuple[SampleKey, ...], horizon: int = 8) -> FlowTargets:
        """Join H0 by immutable parent, episode and step. No row-order assumption.

        The resulting BC-only suffix is explicitly unknown. If an independent
        future teacher is authorized, attach it with dataclasses.replace and
        run FlowTargets.check for the full ordered receipt intersection.
        """
        if not keys or type(horizon) is not int or not 1 <= horizon <= 8:
            raise ValueError("Expected observed roots and H1..H8")
        commands = torch.full((len(keys), horizon, 7), float("nan"), dtype=torch.float32)
        expert = torch.zeros((len(keys), horizon), dtype=torch.bool)
        for n, key in enumerate(keys):
            if (
                key.interface != "D293_OSC"
                or key.reference_frame != "world"
                or key.horizon != 0
                or key.world != 0
                or key.source_version != "D293_fit/physical-v1"
            ):
                raise ValueError("Expected original D293 fit root")
            match = self.rows.get((key.parent, key.root))
            if match is None:
                raise ValueError("No signed BC for this root and parent split")
            row, length = match
            end = min(length, horizon)
            commands[n, :end] = torch.from_numpy(self.commands[row : row + end])
            expert[n, :end] = True
        return FlowTargets(keys, commands, expert)
