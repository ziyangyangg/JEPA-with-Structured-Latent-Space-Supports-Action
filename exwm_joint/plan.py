"""Validate and print the isolated controls. This module never launches a process."""

import json
from pathlib import Path

from .model import MODES, Config
from .variants import CONTROLLED, loss_weights


def matrix():
    """Read the four modes and ten controls and validate them against executable configurations. Return the registry."""
    doc = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/experiments.json").read_text()
    )
    if len(doc["main"]) != 4 or {r["mode"] for r in doc["main"]} != set(MODES):
        raise ValueError("four main modes required")
    for row in doc["main"]:
        c = Config(row["mode"], variant=row["variant"])
        if row["variant"] != "main" or (c.a_reads_w, c.w_reads_a) != (
            row["a_reads_w"],
            row["w_reads_a"],
        ):
            raise ValueError("mask registry drift")
    if sorted(t["variant"] for t in doc["controls"]) != sorted(
        set(CONTROLLED) - {"main"}
    ):
        raise ValueError("control registry drift")
    for x in doc["controls"]:
        Config(x["mode"], variant=x["variant"])
        loss_weights(x["variant"])
    return doc


if __name__ == "__main__":
    data = matrix()
    for row in data["main"] + data["controls"]:
        print(f"--mode {row['mode']} --variant {row['variant']}")
