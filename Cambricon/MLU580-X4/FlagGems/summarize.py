#!/usr/bin/env python3
"""Validate and summarize FlagGems measurements from one MLU580-X4 run."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(run):
    if (run / "exit-status.txt").read_text().strip() != "0":
        raise ValueError("The benchmark did not exit successfully.")
    metadata = (run / "environment.log").read_text(encoding="utf-8").splitlines()
    card = next(int(line.split("=")[1]) for line in metadata if line.startswith("physical_card="))
    commit = next(line.split("=")[1] for line in metadata if line.startswith("flag_gems_commit="))
    own_pid = (run / "benchmark-pid.txt").read_text().strip()
    monitor = (run / "device.log").read_text(encoding="utf-8").splitlines()
    samples = [float(line.split()[1]) for line in monitor if line.startswith("sample ")]
    if not samples or any(line == "cnmon_error" or line == "foreign_process_detected"
                          or (line.startswith("process ") and line.split()[1] != own_pid)
                          for line in monitor):
        raise ValueError("CNMon reported an error or another process on the selected card.")

    cases = json.loads((run / "cases.json").read_text(encoding="utf-8"))
    dispatch = json.loads((run / "dispatch.json").read_text(encoding="utf-8"))
    grouped = defaultdict(list)
    with (run / "observations.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            grouped[row["case_id"]].append(row)
    ids = {case["case_id"] for case in cases}
    if set(grouped) != ids or set(dispatch) != ids:
        raise ValueError("The measurement or dispatch records do not cover the case manifest.")

    labels = []
    for case in cases:
        ident = case["case_id"]
        rows = grouped[ident]
        if ([row.get("batch") for row in rows] != [1, 2, 3, 4, 5]
                or any(row.get("correctness") != "passed" or row.get("calls") != 100
                       or not math.isfinite(row["mean_us"]) or row["mean_us"] <= 0
                       for row in rows)):
            raise ValueError(f"Incomplete or invalid measurement for {ident}")
        if not dispatch[ident]:
            raise ValueError(f"No device kernel trace for {ident}")
        if rows[0]["begin"] < samples[0] or rows[-1]["end"] > samples[-1]+2:
            raise ValueError(f"CNMon samples do not cover the timing window for {ident}")
        if len({row["timing_method"] for row in rows}) != 1:
            raise ValueError(f"Mixed timing methods for {ident}")
        latencies = [row["mean_us"] for row in rows]
        average = statistics.mean(latencies)
        row = rows[0]
        labels.append({
            **case,
            "physical_card": card,
            "flaggems_commit": commit,
            "timing_method": row["timing_method"],
            "device_latency_us": statistics.median(latencies),
            "min_batch_mean_us": min(latencies),
            "max_batch_mean_us": max(latencies),
            "batch_cv_pct": 100*statistics.pstdev(latencies)/average,
            "batch_count_measured": len(rows),
            "calls_per_batch": row["calls"],
            "max_abs_error": max(r["max_abs_error"] for r in rows),
            "correctness": row["correctness"],
            "tuned_config": row["tuned_config"],
            "kernels": dispatch[ident],
        })
    output = run / "labels.csv"
    with output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(labels[0]))
        writer.writeheader()
        for row in labels:
            writer.writerow({**row, "kernels": json.dumps(row["kernels"]),
                             "tuned_config": json.dumps(row["tuned_config"])})
    return output, len(labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    output, count = summarize(parser.parse_args().run_directory)
    print(f"{count} labels written to {output}")
