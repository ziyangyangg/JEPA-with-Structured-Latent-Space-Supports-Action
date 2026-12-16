"""Summarize Panda control clocks for explicitly selected public LIBERO source files."""

import argparse
import json
from pathlib import Path

from benchmarks.libero import SUITES, catalog, inspect_file


def main():
    """Check every demo of each selected suite and print per-suite counts with audit scope."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--suites", choices=SUITES, nargs="+", required=True)
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help="Read clocks and command arrays without checking whole-file hashes",
    )
    a = p.parse_args()
    if len(set(a.suites)) != len(a.suites):
        p.error("Each suite must be counted once")
    results = {}
    for suite in a.suites:
        rows = [
            inspect_file(a.root, x, metadata_only=a.metadata_only)
            for x in catalog().values()
            if x["suite"] == suite
        ]
        results[suite] = {
            k: sum(r[k] for r in rows) for k, v in rows[0].items() if type(v) is int
        }
    print(
        json.dumps(
            {
                "scope": "Native state, command and joint arrays. RGB storage shapes only. No train permission.",
                "verified_full_file_sha256": not a.metadata_only,
                "suites": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
