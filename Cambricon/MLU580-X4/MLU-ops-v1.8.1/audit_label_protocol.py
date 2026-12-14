#!/usr/bin/env python3
"""Audit the archived current dataset against the December 7 label requirements."""

import csv
import json
from pathlib import Path
import sys


REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from benchmark import has_kernel_trace


def main():
    root = Path(__file__).resolve().parent
    index = root / "results/current.json"
    dataset = json.loads(index.read_text(encoding="utf-8"))
    total, missing, incomplete = 0, 0, 0
    for operator, entry in sorted(dataset["operators"].items()):
        with (index.parent / entry["labels"]).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        valid = sum(has_kernel_trace(row) for row in rows)
        total += len(rows)
        missing += len(rows) - valid
        incomplete += valid != len(rows)
        print(f"{'PASS' if valid == len(rows) else 'INCOMPLETE'} {operator}: "
              f"{valid}/{len(rows)} labels have actual kernel traces")
    print(json.dumps({"labels": total, "missing_kernel_traces": missing,
                      "incomplete_operators": incomplete}))
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
