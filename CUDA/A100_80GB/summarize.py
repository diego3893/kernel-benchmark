#!/usr/bin/env python3
"""Verify the CUDA measurement grid and build the prediction labels."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


PINS = {"cutlass": "ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e",
        "flaggems": "2f40eaf6f323327cf53b94f30f3a6c343149dcfa"}


def pack(obj):
    return json.dumps(obj, separators=(",", ":"))


def csv_file(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def activity(path, card):
    timestamps, active = set(), []
    for line in path.read_text().splitlines():
        cols = line.split()
        if len(cols) < 7 or not cols[0].isdigit() or cols[2] != card:
            continue
        when = datetime.strptime(" ".join(cols[:2]), "%Y%m%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        timestamps.add(when)
        if cols[3].isdigit() and any(value.isdigit() and int(value) > 0 for value in cols[5:7]):
            active.append((when, int(cols[3]), cols[-1]))
    if not timestamps:
        raise ValueError(f"No process monitor samples in {path}")
    return sorted(timestamps), active


def status(row, monitor, active, own_pid, benchmark_pids):
    if row.get("correctness") != "passed":
        return "correctness_failed"
    latency = row.get("mean_us", 0)
    if not math.isfinite(latency) or latency <= 0:
        return "invalid_time"
    begin, end = row.get("begin"), row.get("end")
    if begin is None or end is None or end < begin or not own_pid:
        return "missing_timing_metadata"
    if not any(begin - 1.5 <= stamp <= end + 1.5 for stamp in monitor):
        return "missing_gpu_monitor"
    if any(pid not in benchmark_pids and begin - 1 <= stamp <= end + 1 for stamp, pid, _ in active):
        return "concurrent_gpu_activity"
    return "passed"


def read_backend(run, backend):
    folder = run / backend
    raw = folder / "observations.jsonl"
    if not raw.is_file():
        return None
    card = (folder / "physical-card.txt").read_text().strip()
    monitor, active = activity(folder / "gpu-processes.log", card)
    host_pid = folder / "container-host-pid.txt"
    container_pid = int(host_pid.read_text()) if backend == "flaggems" and host_pid.is_file() else None
    benchmark_pids = {container_pid} if container_pid else set()
    dispatch_path = folder / "dispatch.json"
    dispatch = json.loads(dispatch_path.read_text()) if dispatch_path.is_file() else {}
    original_pids = folder / "benchmark-pids.json"
    if original_pids.is_file():
        benchmark_pids.update(json.loads(original_pids.read_text()))
    rows = defaultdict(list)
    for line in raw.read_text().splitlines():
        row = json.loads(line)
        if row["case_id"] in dispatch:
            row["kernel_names"] = dispatch[row["case_id"]]
        if row.get("pid"):
            benchmark_pids.add(row["pid"])
        rows[row["case_id"]].append(row)
    return card, monitor, active, container_pid, benchmark_pids, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--batches", type=int, default=5)
    args = parser.parse_args()
    run = args.run
    cases = json.loads((run / "cases.json").read_text())
    by_backend = {backend: read_backend(run, backend) for backend in PINS}
    accepted, observations, excluded = [], [], []
    for case in cases:
        identifier, backend = case["case_id"], case["library"]
        result = by_backend[backend]
        if result is None:
            excluded.append({"case_id": identifier, "reason": "backend_not_run", "valid_batches": 0})
            continue
        card, monitor, active, container_pid, benchmark_pids, records = result
        valid, failures, kernels = {}, [], set()
        for row in records.get(identifier, []):
            state = status(row, monitor, active, row.get("pid", container_pid), benchmark_pids)
            batch = row.get("batch")
            if state == "passed" and row.get("calls") == 100 and batch in range(1, args.batches + 1) and batch not in valid:
                valid[batch] = row["mean_us"]
                kernels.update(row.get("kernel_names", ()))
            else:
                if state == "passed":
                    state = "unexpected_batch_protocol"
                failures.append(state)
            observations.append({"case_id": identifier, "physical_gpu": card, "batch": batch,
                                 "status": state, "mean_us": row.get("mean_us"), "calls": row.get("calls"),
                                 "begin_epoch": row.get("begin"), "end_epoch": row.get("end"),
                                 "raw_csv": row.get("raw_csv"), "error": row.get("error")})
        if len(valid) != args.batches or failures or not kernels:
            excluded.append({"case_id": identifier, "reason": ",".join(sorted(set(failures))) or "missing_batches_or_kernel",
                             "valid_batches": len(valid)})
            continue
        means = [value for _, value in sorted(valid.items())]
        median = statistics.median(means)
        flops = 2 * case["m"] * case["n"] * case["k"] * case["batch_count"]
        model_path = run / backend / "device-name.txt"
        model = model_path.read_text().strip() if model_path.exists() else "NVIDIA A100 80GB PCIe"
        accepted.append({**case, "tile": pack(case["tile"]) if case["tile"] else None,
                         "physical_gpu": card, "device": model, "commit": PINS[backend],
                         "latency_us": median, "throughput_tflops": flops / (median * 1e6),
                         "batch_means_us": pack(means), "spread_fraction": (max(means) - min(means)) / median,
                         "correctness": "passed", "kernel_names": pack(sorted(kernels))})
    csv_file(run / "labels.csv", list(cases[0]) + ["physical_gpu", "device", "commit", "latency_us",
                                                   "throughput_tflops", "batch_means_us", "spread_fraction",
                                                   "correctness", "kernel_names"], accepted)
    csv_file(run / "observations.csv", ["case_id", "physical_gpu", "batch", "status", "mean_us", "calls",
                                        "begin_epoch", "end_epoch", "raw_csv", "error"], observations)
    csv_file(run / "excluded.csv", ["case_id", "reason", "valid_batches"], excluded)
    summary = {"cases": len(cases), "valid_labels": len(accepted), "excluded": len(excluded),
               "observations": len(observations), "valid_by_operation": dict(Counter(row["operation"] for row in accepted)),
               "observations_by_status": dict(Counter(row["status"] for row in observations))}
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return int(bool(excluded))


if __name__ == "__main__":
    raise SystemExit(main())
