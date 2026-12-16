"""Check a complete, paired, one-seed success panel. No simulator, score submission or test discovery."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.libero import SUITES, catalog
from exwm_core.bridge.manifest import require

PROFILES = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/benchmarks.json").read_text()
)["profiles"]


def compare(manifest, base, ours):
    """Align two episode reports by case identity under one hashed protocol. Return paired counts and three success summaries."""
    spec = PROFILES[manifest["profile"]]
    for field in (
        "evaluator_commit",
        "task_catalog_sha256",
        "instructions_sha256",
        "controller",
        "step_limits",
        "views",
        "training_scope",
    ):
        require(bool(manifest.get(field)), field)
    digest = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    cases = manifest["cases"]
    ids = [x["id"] for x in cases]
    require(
        bool(cases)
        and all(isinstance(k, str) and k for k in ids)
        and len(set(ids)) == len(ids),
        "empty or duplicate evaluation case",
    )
    groups = {x["group"] for x in cases}
    tasks = {x["task"] for x in cases}
    require(all(groups) and all(tasks), "missing identities")
    require(
        len(cases) == spec.get("cases", len(cases))
        and len(tasks) == spec.get("tasks", len(tasks)),
        "incomplete task catalog",
    )
    require(
        groups == set(spec.get("groups", groups))
        and len(groups) == spec.get("group_count", len(groups))
        and tasks == set(spec.get("task_ids", tasks)),
        "changed groups/tasks",
    )
    if manifest["profile"] == "libero40":
        mapping = dict(zip(SUITES, spec["groups"], strict=True))
        counts = Counter((c["group"], c["task"]) for c in cases)
        expected = {(mapping[suite], uid): spec["trials"] for suite, uid in catalog()}
        require(
            counts == expected, "Expected 50 trials for each official task in its suite"
        )

    def read(run):
        """Check a model result against the complete case panel and return successes ordered by manifest ID."""
        require(
            run["protocol_sha256"] == digest
            and run["checkpoint_sha256"]
            and run["model"],
            "protocol or checkpoint missing",
        )
        records = run["episodes"]
        table = {x["id"]: x["success"] for x in records}
        require(
            len(table) == len(records)
            and set(table) == set(ids)
            and all(type(v) is bool for v in table.values()),
            "duplicate, missing or unknown result",
        )
        return [float(table[k]) for k in ids]

    require(base["seed"] == ours["seed"], "training seed mismatch")
    pair = np.array([read(base), read(ours)]).T
    by_task = defaultdict(list)
    by_group = defaultdict(list)
    for item, values in zip(cases, pair, strict=True):
        by_task[item["task"]].append(values)
        by_group[item["group"]].append(values)
    delta = pair[:, 1] - pair[:, 0]
    scores = {"episode_mean": pair.mean(axis=0).tolist()}
    breakdown = {}
    for key, table in [("task", by_task), ("group", by_group)]:
        breakdown[key] = {k: np.mean(v, axis=0).tolist() for k, v in table.items()}
        scores[key + "_macro"] = np.mean(list(breakdown[key].values()), axis=0).tolist()
    return {
        "scope": "paired success audit only",
        "protocol_sha256": digest,
        "order": [base["model"], ours["model"]],
        "cases": len(ids),
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "primary": spec["primary"],
        "scores": scores,
        "breakdown": breakdown,
        "official_score": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["manifest", "base", "ours"]:
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            compare(
                *(
                    json.loads(q.read_text())
                    for q in (args.manifest, args.base, args.ours)
                )
            ),
            allow_nan=False,
            indent=2,
        )
    )
