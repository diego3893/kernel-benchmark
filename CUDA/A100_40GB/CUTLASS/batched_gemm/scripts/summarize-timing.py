"""Rebuild the archived latency labels from the two raw timing rounds."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


COMMIT = "ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"
ROUND_DIRS = ("timing", "timing-confirm")
BATCHES_PER_ROUND = 5
CALLS_PER_BATCH = 100


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run = parser.parse_args().run_dir
    dataset = Path(__file__).resolve().parents[1]
    cases = {row["case_id"]: row for row in json.loads((dataset / "cases.json").read_text())}
    with (run / "device.csv").open(newline="") as stream:
        device = next(csv.DictReader(stream, skipinitialspace=True))
    if device["name"] != "NVIDIA A100-PCIE-40GB":
        raise ValueError(f"Unexpected GPU model: {device['name']}")

    samples = defaultdict(list)
    observations = []
    for round_number, folder in enumerate(ROUND_DIRS, start=1):
        seen = set()
        with (run / folder / "observations.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                case_id, number = row["case_id"], row["batch"]
                case = cases[case_id]
                key = (case_id, number)
                raw_csv = Path(folder) / row["raw_csv"]
                mean_us = row["mean_us"]
                if (
                    key in seen
                    or number not in range(1, BATCHES_PER_ROUND + 1)
                    or row["calls"] != CALLS_PER_BATCH
                    or row["return_code"] != 0
                    or row["correctness"] != "passed"
                    or "reference_device" not in row["verification_providers"]
                    or row["kernel_names"] != [case["kernel_filter"]]
                    or not math.isfinite(mean_us)
                    or mean_us <= 0
                    or not (run / raw_csv).is_file()
                ):
                    raise ValueError(f"Invalid batch in {folder}: {key}")
                seen.add(key)
                samples[case_id].append(mean_us)
                observations.append({
                    "case_id": case_id,
                    "physical_gpu": int(device["index"]),
                    "batch": (round_number - 1) * BATCHES_PER_ROUND + number,
                    "round": round_number,
                    "batch_in_round": number,
                    "status": row["correctness"],
                    "mean_us": mean_us,
                    "calls": row["calls"],
                    "begin_epoch": row["begin"],
                    "end_epoch": row["end"],
                    "raw_csv": raw_csv.as_posix(),
                })
        if len(seen) != len(cases) * BATCHES_PER_ROUND:
            raise ValueError(f"Missing observations in {folder}")

    labels = []
    for case_id, case in cases.items():
        means = samples[case_id]
        latency = statistics.median(means)
        work = 2 * case["batch_count"] * case["m"] * case["n"] * case["k"]
        labels.append({
            **case,
            "tile": json.dumps(case["tile"], separators=(",", ":")),
            "physical_gpu": int(device["index"]),
            "device": device["name"],
            "commit": COMMIT,
            "latency_us": latency,
            "throughput_tflops": work / latency / 1e6,
            "batch_means_us": json.dumps(means, separators=(",", ":")),
            "spread_fraction": (max(means) - min(means)) / latency,
            "correctness": "passed",
            "kernel_names": json.dumps([case["kernel_filter"]]),
        })

    write_csv(run / "labels.csv", labels)
    write_csv(run / "observations.csv", observations)
    summary = {
        "cases": len(cases),
        "valid_labels": len(labels),
        "excluded": 0,
        "observations": len(observations),
        "observations_by_status": {"passed": len(observations)},
    }
    with (run / "summary.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
