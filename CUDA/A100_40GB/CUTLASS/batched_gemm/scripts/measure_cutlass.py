#!/usr/bin/env python3
"""Collect CUTLASS Profiler CSV and require a passing reference provider."""

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path


def run_case(profiler, case, output, repeats, batch):
    raw = output / f"{case['case_id']}.repeat-{batch:02d}"
    dtype = case["dtype"]
    command = [str(profiler), "--operation=Gemm", "--providers=cutlass", "--device=0",
               f"--kernels={case['kernel_filter']}", f"--m={case['m']}", f"--n={case['n']}",
               f"--k={case['k']}", f"--batch-count={case['batch_count']}", "--alpha=1", "--beta=0",
               f"--A={dtype}:row", f"--B={dtype}:column", "--C=f32:column", "--accumulator-type=f32",
               "--verification-enabled=true", "--verification-providers=device,cublas", "--epsilon=0.05",
               "--nonzero-floor=0.02", "--dist=uniform,min:-1,max:1", "--seed=23", "--workspace-count=1",
               "--warmup-iterations=50", f"--profiling-iterations={repeats}", "--use-cuda-graphs=true",
               f"--output={raw}"]
    begin = time.time()
    log_path = raw.with_suffix(raw.suffix + ".log")
    with log_path.open("w", encoding="utf-8") as log:
        log.write(" ".join(command) + "\n")
        log.flush()
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as proc:
            try:
                status = proc.wait(timeout=100)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
            pid = proc.pid
    row = {"case_id": case["case_id"], "batch": batch, "pid": pid, "begin": begin, "end": time.time(),
           "return_code": status, "calls": repeats}
    paths = list(output.glob(raw.name + "*.csv"))
    if status or len(paths) != 1:
        return {**row, "correctness": "failed", "error": "Missing profiler CSV or nonzero exit"}
    with paths[0].open(newline="", encoding="utf-8") as stream:
        found = [item for item in csv.DictReader(stream) if item.get("Operation") == case["kernel_filter"]]
    if len(found) != 1:
        return {**row, "correctness": "failed", "error": "Profiler CSV does not have one matching operation"}
    entry = found[0]
    verified_by = re.findall(r"^\s*(reference_device|cuBLAS):\s*Passed\b", log_path.read_text(), re.MULTILINE)
    verified = (entry.get("Status", "").lower() == "success"
                and entry.get("Disposition", "").lower() == "passed"
                and bool(verified_by))
    return {**row, "correctness": "passed" if verified else "failed", "raw_csv": paths[0].name,
            "mean_us": 1000 * float(entry.get("Runtime") or 0), "kernel_names": [entry["Operation"]],
            "verification_providers": verified_by, "profiler_fields": entry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiler", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = [case for case in json.loads(args.cases.read_text()) if case["library"] == "cutlass"]
    failed = False
    with (args.output / "observations.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
        for case in selected[:args.limit]:
            for batch in range(1, args.batches + 1):
                try:
                    row = run_case(args.profiler.resolve(), case, args.output.resolve(), args.calls, batch)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    row = {"case_id": case["case_id"], "batch": batch, "correctness": "failed", "error": repr(error)}
                stream.write(json.dumps(row) + "\n")
                if row["correctness"] != "passed":
                    failed = True
                    break
            print(case["case_id"], row["correctness"], flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
