import json
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from measure_cutlass import run_case

work = Path(__file__).resolve().parent
profiler = work / "build/tools/profiler/cutlass_profiler"
output = work / (sys.argv[1] if len(sys.argv) > 1 else "timing")
output.mkdir(exist_ok=False)
cases = {v["batch_count"]: v for v in json.loads((work/"cases.json").read_text())}
assert set(cases) == {2, 32}
assert len({v["kernel_filter"] for v in cases.values()}) == 1
rows = {2: [], 32: []}
with (output/"observations.jsonl").open("x", buffering=1) as stream:
    for repeat in range(1, 6):
        for q in (2, 32) if repeat % 2 else (32, 2):
            row = run_case(profiler, cases[q], output, 100, repeat)
            stream.write(json.dumps(row) + "\n")
            if row["correctness"] != "passed":
                raise SystemExit(f"Verification failed: {row}")
            rows[q].append(row["mean_us"])
            print(f"b{q} repeat {repeat}: {row['mean_us']:.6f} us {row['verification_providers']}", flush=True)
summary = {q: {"batches_us": values, "median_us": statistics.median(values),
               "useful_flop": 2 * q * 64 * 128 * 128,
               "tflops": 2 * q * 64 * 128 * 128 / statistics.median(values) / 1e6}
           for q, values in rows.items()}
(output/"summary.json").write_text(json.dumps(summary, indent=2))
