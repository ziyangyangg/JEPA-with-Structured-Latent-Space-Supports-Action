"""Read official LIBERO demonstration clocks and enumerate LIBERO or Plus evaluation tasks.

No simulator is imported at module load. The two upstream packages share an import
name, so supply the benchmark suite objects from the active evaluation environment.
Model inputs never come from the per-step audit metrics or simulator ground truth.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from exwm_core.bridge.manifest import checked, require

REGISTRY = Path(__file__).resolve().parents[1] / "configs/libero40.json"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PROFILES = ("libero40", "plus_released", "plus_corrected")


PLUS_SIZES = dict(zip(SUITES, (2402, 2518, 2591, 2519), strict=True))


def catalog():
    """Return four suites of ten public file identities, keyed by (suite, task UID)."""
    records = json.loads(REGISTRY.read_text())["tasks"]
    by_key = {(x["suite"], x["uid"]): x for x in records}
    require(
        len(records) == len(by_key) == 40
        and {(x["suite"], x["index"]) for x in records}
        == {(s, i) for s in SUITES for i in range(10)},
        "Expected four complete LIBERO suites",
    )
    return by_key


def check_episode(ep):
    """Return one demo's clock/command diagnostics. No permission or action shift is inferred.

    states [T,S] contains time in column 0. Compare the seven joint and two
    finger coordinates in obs [T,9] to both candidate boundaries. A frame
    with no successor cannot participate in the shifted comparison.
    """
    obs = ep["obs"]
    commands = ep["actions"][:]
    t = len(commands)
    s = ep["states"][:]
    joints = obs["joint_states"][:]
    fingers = obs["gripper_states"][:]
    require(
        t > 1
        and commands.shape == (t, 7)
        and joints.shape == (t, 7)
        and fingers.shape == (t, 2)
        and s.ndim == 2
        and s.shape[0] == t
        and s.shape[1] >= 10,
        "Invalid Panda demo dimensions",
    )
    require(
        all(np.isfinite(x).all() for x in (commands, s, joints, fingers)),
        "Nonfinite native data",
    )
    for name in ("agentview_rgb", "eye_in_hand_rgb"):
        frames = obs[name]
        require(
            frames.shape == (t, 128, 128, 3) and frames.dtype == np.uint8,
            "Invalid RGB storage",
        )
    q = np.concatenate((joints, fingers), axis=-1)
    pre = np.max(np.abs(q[:-1] - s[:-1, 1:10]), axis=-1) <= 1e-8
    post = np.max(np.abs(q[:-1] - s[1:, 1:10]), axis=-1) <= 1e-8
    clock = np.isclose(np.diff(s[:, 0]), 0.05, rtol=0, atol=1e-8)
    return {
        "commands": t,
        "pairs": t - 1,
        "clock_bad": int((~clock).sum()),
        "same_only": int((pre & ~post).sum()),
        "next_only": int((post & ~pre).sum()),
        "ambiguous": int((pre & post).sum()),
        "neither": int((~pre & ~post).sum()),
        "arm_outside_unit": int((np.abs(commands[:, :6]) > 1).any(-1).sum()),
        "nonbinary_jaw": int((np.abs(commands[:, 6]) != 1).sum()),
    }


def inspect_file(root: Path, entry, *, limit=0, metadata_only=False):
    """Check one catalog entry locally. Return aggregate counters, never pixels or a fit mask.

    A positive limit inspects only a prefix of demos. metadata_only skips
    the full file digest, but still compares numeric state and action rows.
    """
    import h5py

    path = (root / entry["hdf5"]).resolve(strict=True)
    require(
        path.is_relative_to(root.resolve())
        and path.stat().st_size == entry["bytes"]
        and limit >= 0,
        "File identity or limit",
    )
    if not metadata_only:
        checked(path, entry["sha256"])
    with h5py.File(path, "r") as f:
        data = f["data"]
        env = json.loads(data.attrs["env_args"])["env_kwargs"]
        require(
            Path(data.attrs["bddl_file_name"]).stem == entry["uid"]
            and env["control_freq"] == 20
            and env["robots"] == ["Panda"]
            and env["controller_configs"]["type"] == "OSC_POSE",
            "Task, controller or clock mismatch",
        )
        demos = int(data.attrs["num_demos"])
        require(demos == len(data) and demos > 0, "Episode count mismatch")
        n = min(limit or demos, demos)
        stats = [check_episode(data[f"demo_{i}"]) for i in range(n)]
    return dict(
        suite=entry["suite"],
        task=entry["uid"],
        demos_checked=n,
        demos_available=demos,
        full_sha256=not metadata_only,
        can_train=False,
        camera_timing_verified=False,
        execution_verified=False,
        **{key: sum(row[key] for row in stats) for key in stats[0]},
    )


@dataclass(frozen=True)
class TaskCase:
    """A simulator-side task handle. Only the unmodified instruction is a policy condition."""

    suite: str
    index: int
    uid: str
    instruction: str
    trials: int


def evaluation_tasks(suites: Mapping, profile: str) -> Iterator[TaskCase]:
    """Validate an installed suite, then yield its native task order without loading initial states.

    A caller supplies the four objects returned by the chosen upstream
    benchmark package. Corrected prompts require a separately pinned mapping.
    """
    require(
        profile in ("libero40", "plus_released") and set(suites) == set(SUITES),
        "Expected official suites and released instructions",
    )
    plus = profile == "plus_released"
    expected = catalog()
    tasks = []
    for name in SUITES:
        suite = suites[name]
        require(suite.name == name, "Wrong benchmark family")
        count = suite.get_num_tasks()
        require(count == (PLUS_SIZES[name] if plus else 10), "Incomplete suite")
        for i in range(count):
            native = suite.get_task(i)
            require(
                native.name
                and isinstance(native.language, str)
                and native.language.strip(),
                "Unknown task instruction",
            )
            require(plus or (name, native.name) in expected, "Unknown standard task")
            tasks.append(
                TaskCase(name, i, native.name, native.language, 1 if plus else 50)
            )
    require(
        len(tasks) == (10030 if plus else 40)
        and len({(t.suite, t.uid) for t in tasks}) == len(tasks),
        "Duplicate or incomplete catalog",
    )
    yield from tasks


def main():
    """List the pinned public catalog or inspect a single explicitly chosen HDF5 file."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--suite", choices=SUITES)
    p.add_argument("--index", type=int, choices=range(10))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help="Skip full file digest in exploratory clock checks",
    )
    a = p.parse_args()
    rows = list(catalog().values())
    if a.root is None:
        if a.suite or a.index is not None or a.limit or a.metadata_only:
            p.error("Specify --root, --suite and --index for a file inspection")
        for x in rows:
            print(x["suite"], x["index"], x["uid"], sep="\t")
        return
    if a.suite is None or a.index is None:
        p.error("Choose a single authorized task with --suite and --index")
    row = next(x for x in rows if x["suite"] == a.suite and x["index"] == a.index)
    print(
        json.dumps(
            inspect_file(a.root, row, limit=a.limit, metadata_only=a.metadata_only),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
