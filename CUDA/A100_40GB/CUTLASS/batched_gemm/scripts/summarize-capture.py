import csv
import json
import re
import statistics
from pathlib import Path

work = Path(__file__).resolve().parent
metric_map = {
    "grid": "launch__grid_size",
    "grid_x": "launch__grid_dim_x",
    "grid_y": "launch__grid_dim_y",
    "grid_z": "launch__grid_dim_z",
    "block": "launch__block_size",
    "registers": "launch__registers_per_thread",
    "active_cycles": "sm__cycles_active.avg",
    "elapsed_cycles": "sm__cycles_elapsed.avg",
    "tensor_insts": "sm__inst_executed_pipe_tensor.sum",
    "tensor_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "dram_r": "dram__bytes_read.sum",
    "dram_w": "dram__bytes_write.sum",
    "l2_r_sectors": "lts__t_sectors_op_read.sum",
    "l2_w_sectors": "lts__t_sectors_op_write.sum",
    "l2_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "duration": "gpu__time_duration.sum",
}

def value(text):
    try:
        return float(text.replace(",", ""))
    except (AttributeError, ValueError):
        return None

def read_capture(path):
    with path.open(newline="") as stream:
        rows = list(csv.reader(line for line in stream if line.startswith('"')))
    keys, units, data = rows
    fields = dict(zip(keys, data))
    assert "cutlass_tensorop_s16816gemm_f16_128x128_32x3_tn_align8" in fields["Kernel Name"]
    selected = {k: value(fields.get(v)) for k, v in metric_map.items()}
    assert all(selected[k] is not None for k in metric_map if k not in ("grid_x", "grid_y", "grid_z")), (path.name, selected)
    assert dict(zip(keys, units))[metric_map["duration"]] in ("nsecond", "ns"), dict(zip(keys, units))[metric_map["duration"]]
    selected["sm_pct"] = 100.0 * selected["active_cycles"] / selected["elapsed_cycles"]
    return selected

report = {}
for q in (2, 32):
    files = sorted((work/"profile").glob(f"b{q}-r*.raw.csv"))
    measures = [read_capture(path) for path in files]
    assert len(measures) == 3, files
    assert all(row["grid"] == q for row in measures), measures
    medians = {k: statistics.median(r[k] for r in measures) for k in measures[0] if measures[0][k] is not None}
    report[q] = {"samples": measures, "medians": medians}
    for k, v in medians.items():
        print(q, k, v, [r[k] for r in measures])
(work/"profile/summary.json").write_text(json.dumps(report, indent=2))
observations = list(map(json.loads, (work/"timing/observations.jsonl").read_text().splitlines()))
expected_pids = {str(x["pid"]) for x in observations}
for path in (work/"profile").glob("b*-r*.log"):
    expected_pids.update(re.findall(r"Connected to process (\d+)", path.read_text()))
samples = 0
others = []
for line in (work/"gpu-processes.log").read_text().splitlines():
    if line.startswith("#"):
        continue
    cols = line.split()
    if len(cols) < 7 or cols[2] != "0":
        continue
    samples += 1
    if cols[3] in expected_pids:
        continue
    if any(x.isdigit() and int(x)>0 for x in cols[5:7]):
        others.append(line)
print("pmon rows:",samples,"foreign active:",len(others))
assert not others, others
