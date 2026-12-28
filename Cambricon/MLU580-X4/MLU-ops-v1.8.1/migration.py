"""Per-operator MLU evaluation and FlashInfer-style dataset export.

MLU uses a native BANG C adapter; it is not a supported upstream FlashInfer runner.
The dataset keeps its Definition/Workload/Solution/Trace relationships and records
MLU-specific build information and the existing median label alongside the mean.
"""

import argparse
from collections import Counter
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time
import threading
import uuid

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
sys.path.insert(0, str(REPO))
from backfill_kernel_traces import kernel_names, wait_idle

UPSTREAM = "9b0c8565f28ba8313cf0e6895133f3c69c305dd3"


class DeviceMonitor:
    def __init__(self, card, output):
        self.card, self.output = card, output
        self.errors = []
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()

    def run(self):
        with self.output.open("w") as stream:
            while not self.stopped.is_set():
                try:
                    snapshot = subprocess.check_output(["cnmon"], text=True, timeout=10)
                    process_text = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid="], text=True, timeout=10)
                    parents = {int(a): int(b) for a, b in (line.split() for line in process_text.splitlines())}
                    foreign = []
                    for line in snapshot.split("Processes:")[-1].splitlines():
                        parts = line.split()
                        if len(parts)<4 or parts[0]!="|" or parts[1]!=str(self.card) or not parts[3].isdigit():
                            continue
                        current, seen = int(parts[3]), set()
                        while current!=os.getpid() and current in parents and current not in seen:
                            seen.add(current)
                            current = parents[current]
                        if current != os.getpid():
                            foreign.append(int(parts[3]))
                    if foreign:
                        self.errors.append(f"Foreign processes on card {self.card}: {foreign}")
                    stream.write(json.dumps({"timestamp": time.time(), "cnmon": snapshot,
                                             "benchmark_pid": os.getpid(), "parents": parents,
                                             "foreign_on_test_card": foreign}) + "\n")
                    stream.flush()
                except Exception as error:
                    self.errors.append(repr(error))
                self.stopped.wait(1)

    def check(self):
        if self.errors:
            raise ValueError("Device monitor rejected the run: " + "; ".join(self.errors[:3]))

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=25)
        if self.thread.is_alive():
            self.errors.append("Device monitor did not stop")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(v, ensure_ascii=False, allow_nan=False) + "\n" for v in values).encode())


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config_for(operator):
    import yaml
    config = yaml.safe_load((operator / "cases.yaml").read_text(encoding="utf-8"))
    cases, protocol = config["cases"], config["protocol"]
    if config["operator"] != operator.name or not cases:
        raise ValueError("Operator/case configuration mismatch")
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case IDs")
    for case in cases:
        if (case["operator"] != operator.name or case["dtype"] not in {"fp32", "fp16"}
                or case["layout"] != "ARRAY" or case["num_elements"] <= 0
                or case["input_shapes"] != [[case["num_elements"]]]
                or case["output_shapes"] != case["input_shapes"]):
            raise ValueError(f"Unsupported workload: {case['case_id']}")
        path = Path(case["case_path"])
        if (path.is_absolute() or ".." in path.parts or path.parts[0] != operator.name
                or path.stem != case["case_id"] or path.suffix != ".prototxt"):
            raise ValueError("Unsafe GTest case path")
        low, high = case["input_distribution"]["uniform"]
        if low>=high or operator.name=="sqrt" and low<0:
            raise ValueError("Invalid unary input distribution")
    for field in ("warmup", "batches", "calls_per_batch", "captured_calls"):
        if not isinstance(protocol[field], int) or protocol[field] <= 0:
            raise ValueError(f"Invalid protocol field: {field}")
    if protocol["calls_per_batch"] % protocol["captured_calls"]:
        raise ValueError("calls_per_batch must be divisible by captured_calls")
    return config


def isolation_report(custom_library):
    """Audit ELF dependencies and imports, not just source text or directory names."""
    dynamic = subprocess.check_output(["readelf", "-d", str(custom_library)], text=True)
    symbols = subprocess.check_output(["nm", "-D", str(custom_library)], text=True)
    needed = re.findall(r"Shared library: \[(.*?)\]", dynamic)
    forbidden = re.compile(r"mluops|cnnl|libtorch|libaten", re.I)
    if any(forbidden.search(name) for name in needed) or re.search(r"\b(?:mluOp|cnnl)[A-Za-z0-9_]*", symbols):
        raise ValueError("Custom binary imports an operator library")
    linked = subprocess.check_output(["ldd", str(custom_library)], text=True)
    if "not found" in linked or any(forbidden.search(line) for line in linked.splitlines()):
        raise ValueError("Custom binary has unresolved or forbidden transitive dependencies")
    if "bench_custom_launch" not in symbols:
        raise ValueError("Custom binary has no independent launch entry")
    return {"status": "PASSED", "needed": needed, "dynamic_section": dynamic,
            "dynamic_symbols": symbols, "ldd": linked, "forbidden_imports": []}


def implementation_fingerprint(operator):
    paths = [operator / "mlu_/kernel.mlu", operator / "mlu_/adapter.py",
             operator / "official_/kernel.cpp", operator / "official_/adapter.py",
             ROOT / "unary_runtime.py", ROOT / "unary_custom_runtime.py", ROOT / "unary_official_runtime.py",
             ROOT / "unary_official.h", Path(__file__)]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def build_commands(operator, workspace):
    source = Path(os.environ.get("MLUOPS_SOURCE", workspace / "mlu-ops-v1.8.1"))
    upstream_build = Path(os.environ.get("MLUOPS_BUILD", workspace / ".checks/mlu-ops-v1.8.1-configure"))
    target = workspace / "build/migration" / operator.name
    common = ["cncc", "--bang-mlu-arch=mtp_613", "-O3", "-shared", "-fPIC", "-std=c++14"]
    if os.environ.get("CAMBRICON_GCC_TOOLCHAIN"):
        common.append("--gcc-toolchain=" + os.environ["CAMBRICON_GCC_TOOLCHAIN"])
    custom = common + [str(operator / "mlu_/kernel.mlu"), "-lcnrt", "-o", str(target / "custom.so")]
    kernel = operator / "mlu_/kernel.mlu"
    if kernel.is_file() and "cnGetCtxConfigParam(" in kernel.read_text(encoding="utf-8"):
        custom[-2:-2] = ["-I" + str(source), "-lcndrv"]
    official = common + [str(operator / "official_/kernel.cpp"), "-I" + str(source),
                         "-I" + str(Path(os.environ["NEUWARE_HOME"]) / "include"),
                         "-L" + str(Path(os.environ["NEUWARE_HOME"]) / "lib64"),
                         "-L" + str(upstream_build / "lib"), "-lmluops", "-lcnrt", "-o", str(target / "official.so")]
    return custom, official


def build(operator, workspace):
    source = Path(os.environ.get("MLUOPS_SOURCE", workspace / "mlu-ops-v1.8.1"))
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError("Unexpected MLU-OPS source revision")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"], check=True)
    target = workspace / "build/migration" / operator.name
    target.mkdir(parents=True, exist_ok=True)
    custom, official = build_commands(operator, workspace)
    with (target / "build.log").open("w") as log:
        for command in (custom, official):
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = isolation_report(target / "custom.so")
    upstream_build = Path(os.environ.get("MLUOPS_BUILD", workspace / ".checks/mlu-ops-v1.8.1-configure"))
    metadata = {"binary_layout": "isolated-unary-v2", "commands": {"custom": custom, "official": official},
                "library_sha256": digest(target / "custom.so"), "official_library_sha256": digest(target / "official.so"),
                "isolation": report, "upstream_commit": revision,
                "upstream_library_sha256": digest(upstream_build / "lib/libmluops.so.1"),
                "gtest_sha256": digest(upstream_build / "test/mluop_gtest"),
                "source_sha256": implementation_fingerprint(operator)}
    write(target / "build.json", metadata)
    return target / "custom.so", metadata


class Native:
    """The evaluator selects two different libraries; kernels have no selector."""
    def __init__(self, library, case):
        self.library, self.case = library, case
        self.loaded = {}

    def launch(self, solution, x, output):
        from unary_custom_runtime import CustomKernel
        from unary_official_runtime import OfficialKernel
        if solution not in {0, 1}:
            raise ValueError("Unknown unary solution")
        if solution not in self.loaded:
            cls = CustomKernel if solution == 1 else OfficialKernel
            path = self.library if solution == 1 else self.library.with_name("official.so")
            self.loaded[solution] = cls(path, self.case["num_elements"], int(self.case["dtype"] == "fp16"))
        self.loaded[solution].launch(x, output)

    def close(self):
        for entry in self.loaded.values():
            entry.close()
        self.loaded.clear()


def reference_for(operator):
    spec = importlib.util.spec_from_file_location("migration_reference_" + operator.name, operator / "torch_/ref.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def dispatch_names(document, case_id, solution, operator):
    marker = "migration:" + case_id + ":" + solution
    events = document["traceEvents"]
    ranges = [e for e in events if e.get("name") == marker and e.get("ph") == "X"
              and e.get("cat") == "user_annotation"]
    if len(ranges) != 1:
        raise ValueError(f"Missing unique CPU trace range: {marker}")
    window = ranges[0]
    selected = {"traceEvents": [e for e in events if window["ts"] <= e.get("ts", -1) <= window["ts"] + window["dur"]]}
    names = dict(kernel_names(selected))
    if not names or (solution == "custom" and not all("bench_" + operator + "_vector" in n for n in names)):
        raise ValueError(f"Missing actual kernel identity for {marker}: {names}")
    return names


def make_input(case):
    import torch
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[case["dtype"]]
    distribution = case["input_distribution"]
    generator = torch.Generator().manual_seed(distribution["seed"])
    low, high = distribution["uniform"]
    return torch.empty(case["input_shapes"][0], dtype=torch.float32).uniform_(low, high, generator=generator).to(dtype)


def measure(call, protocol):
    import torch
    for _ in range(protocol["warmup"]):
        call()
    torch.mlu.synchronize()
    graph = torch.mlu.MLUGraph()
    with torch.mlu.graph(graph):
        for _ in range(protocol["captured_calls"]):
            call()
    graph.replay()
    torch.mlu.synchronize()
    means = []
    for _ in range(protocol["batches"]):
        start, stop = torch.mlu.Event(enable_timing=True), torch.mlu.Event(enable_timing=True)
        start.record()
        for _ in range(protocol["calls_per_batch"] // protocol["captured_calls"]):
            graph.replay()
        stop.record()
        stop.synchronize()
        value = start.elapsed_time(stop) * 1000 / protocol["calls_per_batch"]
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid device latency")
        means.append(value)
    return means


def definitions(operator, config):
    result = {}
    for dtype in sorted({c["dtype"] for c in config["cases"]}):
        name = operator.name + "_" + dtype + "_array"
        result[dtype] = {"name": name, "op_type": operator.name,
                         "description": "Elementwise " + operator.name + " on a contiguous 1-D tensor",
                         "tags": ["platform:cambricon", "compute:vector"],
                         "axes": {"N": {"type": "var"}},
                         "inputs": {"x": {"shape": ["N"], "dtype": "float32" if dtype == "fp32" else "float16"}},
                         "outputs": {"output": {"shape": ["N"], "dtype": "float32" if dtype == "fp32" else "float16"}},
                         "constraints": ["N > 0"], "reference": (operator / "torch_/ref.py").read_text()}
    return result


def stage_gtest_inputs(operator, config, destination):
    from generate_cases import tensor, CPU_DIFF
    destination.mkdir(parents=True, exist_ok=True)
    for case in config["cases"]:
        dtype = "FLOAT" if case["dtype"] == "fp32" else "HALF"
        distribution = case["input_distribution"]
        low, high = distribution["uniform"]
        blocks = [f'op_name: "{operator.name}"',
                  tensor("input", "input", case["input_shapes"][0], dtype,
                         random=(distribution["seed"], low, high)),
                  tensor("output", "output", case["output_shapes"][0], dtype), CPU_DIFF, ""]
        path = destination / case["case_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes("\n".join(blocks).encode())
    write(destination / "manifest.json", config["cases"])
    return destination / "manifest.json"


def official_gtest(operator, config, run_id, card, workspace):
    import benchmark
    job = benchmark.Job("mluops", operator)
    env = dict(os.environ, BENCH_WORKSPACE=str(workspace))
    staged = workspace / "build/migration" / operator.name / ("gtest-inputs-" + run_id)
    manifest = stage_gtest_inputs(operator, config, staged)
    env.update(CASE_DIR=str(staged), CASE_MANIFEST=str(manifest))
    benchmark.run_job(job, "mlu580-x4", run_id, [card], config["cases"], env)
    return operator / "results" / run_id / "index.json"


def evaluate(operator, args):
    # Idle gate must precede the first import that could initialize the MLU runtime.
    output = operator / "results" / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    monitor = None
    try:
        if not os.environ.get("NEUWARE_HOME") or os.environ.get("MLU_VISIBLE_DEVICES") != str(args.device):
            raise ValueError("Source env.sh and set MLU_VISIBLE_DEVICES to the selected physical card")
        config = config_for(operator)
        write(output / "config.json", config)
        (output / "cases.yaml").write_bytes((operator / "cases.yaml").read_bytes())
        for sample in range(3):
            wait_idle(args.device, output / f"idle-before-{sample}.log")
            time.sleep(1)
        monitor = DeviceMonitor(args.device, output / "device-monitor.jsonl")
        monitor.start()
        library, build_info = build(operator, args.workspace)
        write(output / "build.json", build_info)
        write(output / "custom-isolation.json", build_info["isolation"])
        (output / "build.log").write_bytes(library.with_name("build.log").read_bytes())
        if args.official_gtest_index:
            upstream_index = args.official_gtest_index.resolve()
            prior = read(upstream_index)
            if (read(upstream_index.parent / prior["manifest"]) != config["cases"]
                    or list(map(int, prior["physical_cards"])) != [args.device]):
                raise ValueError("Reused GTest must have identical cases and physical card")
        else:
            upstream_index = official_gtest(operator, config, args.run_id + "-gtest", args.device, args.workspace)
        write(output / "official-gtest.json", {"index": os.path.relpath(upstream_index, output).replace(os.sep, "/"),
                                              "sha256": digest(upstream_index)})
        wait_idle(args.device, output / "idle-after-gtest.log")
        import torch
        import torch_mlu
        from safetensors.torch import save_file
        if torch.mlu.device_count() != 1:
            raise ValueError("Exactly one MLU must be visible")
        reference = reference_for(operator)
        protocol = config["protocol"]
        environment = {"hardware": torch.mlu.get_device_name(),
                       "libs": {"torch": torch.__version__, "torch_mlu": torch_mlu.__version__,
                                "cncc": subprocess.check_output(["cncc", "--version"], text=True).strip(),
                                "mlu_ops": "1.8.1"}}
        write(output / "environment.json", {**environment, "physical_card": args.device, "pid": os.getpid(),
                                           "timing_method": "mlu_graph_events", "protocol": protocol})
        defs = definitions(operator, config)
        for definition in defs.values():
            write(output / "definitions" / (definition["name"] + ".json"), definition)
        measurements, workloads, labels, trace_jobs = [], [], [], []
        for case in config["cases"]:
            monitor.check()
            cpu_input = make_input(case)
            tensor_path = output / "blob" / (case["case_id"] + ".safetensors")
            tensor_path.parent.mkdir(exist_ok=True)
            save_file({"x": cpu_input}, str(tensor_path))
            workload = {"uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, operator.name + ":" + case["case_id"] + ":" + digest(tensor_path))),
                        "axes": {"N": case["num_elements"]},
                        "inputs": {"x": {"type": "safetensors", "path": tensor_path.relative_to(output).as_posix(), "tensor_key": "x"}}}
            definition = defs[case["dtype"]]["name"]
            workloads.append({"definition": definition, "workload": workload, "solution": None, "evaluation": None})
            x = cpu_input.to("mlu")
            expected = reference(cpu_input).float()
            native = Native(library, case)
            device_output = torch.empty_like(x)
            ref_call = lambda: reference(x, output=device_output)
            ref_means = measure(ref_call, protocol)
            for solution, number in (("official", 0), ("custom", 1)):
                call = lambda number=number: native.launch(number, x, device_output)
                call()
                torch.mlu.synchronize()
                actual = device_output.cpu().float()
                atol, rtol = (1e-5, 1e-5) if case["dtype"] == "fp32" else (protocol["atol"], protocol["rtol"])
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
                error = (actual - expected).abs()
                max_abs = error.max().item()
                max_rel = (error / expected.abs().clamp_min(1e-30)).max().item()
                means = measure(call, protocol)
                name = f"{operator.name}_{case['dtype']}_{solution}_mlu580"
                for batch, value in enumerate(means, 1):
                    measurements.append({"case_id": case["case_id"], "solution": solution, "physical_card": args.device,
                                         "batch": batch, "device_mean_us": value, "calls": protocol["calls_per_batch"],
                                         "reference_mean_us": ref_means[batch - 1], "correctness": "passed"})
                labels.append({"case_id": case["case_id"], "operator": operator.name, "dtype": case["dtype"],
                               "solution": solution, "solution_id": name, "definition": definition,
                               "physical_card": args.device, "device_latency_us": statistics.median(means),
                               "device_mean_latency_us": statistics.mean(means), "batch_means_us": means,
                               "batches": protocol["batches"], "calls_per_batch": protocol["calls_per_batch"],
                               "correctness": "passed", "max_absolute_error": max_abs, "max_relative_error": max_rel,
                               "atol": atol, "rtol": rtol,
                               "reference_latency_us": statistics.mean(ref_means),
                               "reference_batch_means_us": ref_means, "workload": workload, "kernel_trace": {}})
                trace_jobs.append((case, solution, number))
                print(f"PASSED {operator.name}/{case['case_id']} {solution}: {statistics.median(means):.4f} us", flush=True)
            native.close()
        jsonl(output / "observations.jsonl", measurements)
        jsonl(output / "workloads.jsonl", workloads)
        # A separate profiling phase keeps profiling overhead out of measured labels.
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1]
        with torch.profiler.profile(activities=activities) as profiler:
            for case, solution, number in trace_jobs:
                x = make_input(case).to("mlu")
                y = torch.empty_like(x)
                native = Native(library, case)
                torch.mlu.synchronize()
                with torch.profiler.record_function("migration:" + case["case_id"] + ":" + solution):
                    native.launch(number, x, y)
                    torch.mlu.synchronize()
                native.close()
        profiler.export_chrome_trace(str(output / "dispatch.chrome.json"))
        document = read(output / "dispatch.chrome.json")
        # PyTorch MLU uses 'kernel' as the category for device activities.
        for row in labels:
            row["kernel_trace"] = dispatch_names(document, row["case_id"], row["solution"], operator.name)
            row["kernel_trace_source"] = "pytorch_mlu_activity"
        jsonl(output / "labels.jsonl", labels)
        export_solutions(operator, output, defs, build_info)
        traces = []
        for row in labels:
            traces.append({"definition": row["definition"], "solution": row["solution_id"], "workload": row["workload"],
                           "evaluation": {"status": "PASSED", "log": f"Passed CPU reference, 5 timing batches and independent device trace; case={row['case_id']}",
                                          "correctness": {"max_relative_error": row["max_relative_error"], "max_absolute_error": row["max_absolute_error"]},
                                          "performance": {"latency_ms": row["device_mean_latency_us"] / 1000,
                                                          "reference_latency_ms": row["reference_latency_us"] / 1000,
                                                          "speedup_factor": row["reference_latency_us"] / row["device_mean_latency_us"]},
                                          "environment": environment, "timestamp": datetime.now(timezone.utc).isoformat()}})
        jsonl(output / "traces.jsonl", traces)
        monitor.stop()
        monitor.check()
        write(output / "protocol.json", {**protocol, "schema_profile": "flashinfer-trace-mlu-v1",
                                        "latency_ms_statistic": "mean_of_batch_means",
                                        "device_latency_us_statistic": "median_of_batch_means",
                                        "timing_method": "mlu_graph_events", "refresh_cache": False,
                                        "input_preparation_in_timing": False, "allocation_in_timing": False,
                                        "reference": "PyTorch MLU DPS; correctness additionally checked against CPU reference"})
        artifacts = {p.relative_to(output).as_posix(): digest(p) for p in output.rglob("*") if p.is_file()}
        write(output / "artifacts.sha256.json", artifacts)
        report = verify(operator, output)
        write(output / "acceptance.json", report)
        write(operator / "migration.json", {"schema_version": 1, "status": "accepted", "run_id": args.run_id,
                                          "implementation_sha256": implementation_fingerprint(operator),
                                          "index": f"results/{args.run_id}/acceptance.json",
                                          "labels": f"results/{args.run_id}/labels.jsonl",
                                          "traces": f"results/{args.run_id}/traces.jsonl"})
        return 0
    except Exception as error:
        write(output / "failure.json", {"status": "FAILED", "error": repr(error)})
        raise
    finally:
        if monitor and monitor.thread.is_alive():
            monitor.stop()


def export_solutions(operator, output, defs, build_info):
    for definition in defs.values():
        dtype = "fp32" if definition["inputs"]["x"]["dtype"] == "float32" else "fp16"
        for solution in ("official", "custom"):
            name = f"{operator.name}_{dtype}_{solution}_mlu580"
            adapter = "official_" if solution == "official" else "mlu_"
            paths = ([operator / "mlu_/kernel.mlu"] if solution == "custom" else
                     [operator / "official_/kernel.cpp", ROOT / "unary_official.h"])
            paths += [operator / adapter / "adapter.py", ROOT / "unary_runtime.py",
                      ROOT / ("unary_custom_runtime.py" if solution == "custom" else "unary_official_runtime.py")]
            sources = [{"path": p.relative_to(ROOT).as_posix(), "content": p.read_text()} for p in paths]
            selected_build = {"command": build_info["commands"][solution],
                              "library_sha256": build_info["library_sha256" if solution == "custom" else "official_library_sha256"],
                              "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}}
            if solution == "custom":
                selected_build["isolation"] = build_info["isolation"]
            else:
                selected_build["upstream_commit"] = build_info["upstream_commit"]
                selected_build["upstream_library_sha256"] = build_info["upstream_library_sha256"]
            write(output / "solutions" / (name + ".json"), {
                "name": name, "definition": definition["name"],
                "author": "Cambricon MLU-OPS" if solution == "official" else "kernel-benchmark",
                "description": "MLU-OPS v1.8.1 API" if solution == "official" else "Independent BANG C vector kernel",
                "spec": {"language": "python", "target_hardware": ["CAMBRICON_MLU580_X4"],
                         "entry_point": operator.name + "/" + adapter + "/adapter.py::run", "destination_passing_style": True,
                         "dependencies": ["CNToolkit"] + (["MLU-OPS==1.8.1"] if solution == "official" else [])},
                "sources": sources, "mlu_extension": {"language": "bangc", "binary": "official.so" if solution == "official" else "custom.so",
                                                      "build": selected_build, "upstream_runner_supported": False}})


def verify(operator, output):
    config = read(output / "config.json")
    def rows(name):
        return [json.loads(line) for line in (output / name).read_text().splitlines()]
    labels, observations, traces = rows("labels.jsonl"), rows("observations.jsonl"), rows("traces.jsonl")
    cases = {c["case_id"]: c for c in config["cases"]}
    expected = {(c["case_id"], s) for c in config["cases"] for s in ("official", "custom")}
    actual = {(r["case_id"], r["solution"]) for r in labels}
    if (actual != expected or len(labels) != len(expected) or len(traces) != len(labels)
            or len(observations) != len(labels)*config["protocol"]["batches"]):
        raise ValueError("Incomplete migration case/solution grid")
    hashes = read(output / "artifacts.sha256.json")
    for name, checksum in hashes.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe artifact path")
        if digest(output / name) != checksum:
            raise ValueError(f"Artifact SHA-256 mismatch: {name}")
    build_info = read(output / "build.json")
    isolated = build_info.get("binary_layout") == "isolated-unary-v2"
    if isolated:
        isolation = read(output / "custom-isolation.json")
        if (isolation != build_info["isolation"] or isolation.get("status") != "PASSED"
                or isolation.get("forbidden_imports") != []
                or any(re.search(r"mluops|cnnl|libtorch|libaten", item, re.I) for item in isolation["needed"])
                or re.search(r"\b(?:mluOp|cnnl)[A-Za-z0-9_]*", isolation["dynamic_symbols"])):
            raise ValueError("Custom library isolation evidence failed")
    document = read(output / "dispatch.chrome.json")
    for row, trace in zip(labels, traces):
        batches = [r for r in observations if (r["case_id"], r["solution"]) == (row["case_id"], row["solution"])]
        values = [r["device_mean_us"] for r in batches]
        if (len(values) != config["protocol"]["batches"] or not row["kernel_trace"]
                or {r["batch"] for r in batches} != set(range(1, config["protocol"]["batches"] + 1))
                or any(r["calls"] != config["protocol"]["calls_per_batch"] for r in batches)
                or any(r["correctness"] != "passed" or not math.isfinite(r["device_mean_us"])
                       or r["device_mean_us"] <= 0 for r in batches)
                or statistics.median(values) != row["device_latency_us"]
                or statistics.mean(values) != row["device_mean_latency_us"]
                or trace["evaluation"]["performance"]["latency_ms"] != statistics.mean(values) / 1000
                or trace["solution"] != row["solution_id"] or trace["workload"] != row["workload"]):
            raise ValueError("Label/trace/timing inconsistency")
        if dispatch_names(document, row["case_id"], row["solution"], operator.name) != row["kernel_trace"]:
            raise ValueError("Kernel identities differ from original activity trace")
        case = cases[row["case_id"]]
        tensor_path = row["workload"]["inputs"]["x"]["path"]
        if tensor_path not in hashes:
            raise ValueError("Workload input is not covered by artifact hashes")
        with (output / tensor_path).open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(header_size))
            tensor = header["x"]
            expected_dtype = "F32" if case["dtype"] == "fp32" else "F16"
            if (tensor["dtype"] != expected_dtype or tensor["shape"] != case["input_shapes"][0]
                    or row["workload"]["axes"] != {"N": case["num_elements"]}):
                raise ValueError("Workload shape/dtype mismatch")
        if (row["correctness"] != "passed" or trace["evaluation"]["status"] != "PASSED"
                or not math.isfinite(row["max_absolute_error"]) or not math.isfinite(row["max_relative_error"])
                or row["max_absolute_error"] > row["atol"] and row["max_relative_error"] > row["rtol"]):
            raise ValueError("Numerical acceptance evidence failed")
        solution = read(output / "solutions" / (row["solution_id"] + ".json"))
        definition = read(output / "definitions" / (row["definition"] + ".json"))
        if solution["definition"] != definition["name"] or trace["definition"] != definition["name"]:
            raise ValueError("Definition/solution linkage mismatch")
        if isolated and row["solution"] == "custom":
            if solution["spec"]["dependencies"] != ["CNToolkit"]:
                raise ValueError("Custom solution declares an operator-library dependency")
            if any(re.search(r"mluOp|cnnl|MLUOP|BENCH_OFFICIAL|OfficialKernel|official\.so", source["content"])
                   for source in solution["sources"]):
                raise ValueError("Official operator code leaked into the custom solution bundle")
    samples = rows("device-monitor.jsonl")
    if not samples or any(sample["foreign_on_test_card"] for sample in samples):
        raise ValueError("Missing or contaminated device monitor samples")
    # Official GTest evidence is a separate, required acceptance gate.
    sys.path.insert(0, str(REPO))
    from benchmark import validate_records, Job
    gtest = read(output / "official-gtest.json")
    index_path = (output / gtest["index"]).resolve()
    if digest(index_path) != gtest["sha256"]:
        raise ValueError("Official GTest index changed")
    index = read(index_path)
    validate_records(Job("mluops", operator), index_path.parent, read(index_path.parent / index["manifest"]),
                     index["physical_cards"], index["batch_records_per_label"], index["observations"], labels_name=index["labels"])
    gtest_artifacts = audit_gtest(index_path, config)
    return {"status": "PASSED", "operator": operator.name, "cases": len(config["cases"]),
            "solutions": ["official", "custom"], "labels": len(labels), "batch_records": len(observations),
            "traces": len(traces), "hashed_artifacts": len(hashes), "official_gtest_labels": index["valid_labels"],
            "missing_kernel_traces": 0, "legacy_results_preserved": True,
            "device_monitor_samples": len(samples), "foreign_process_samples": 0,
            "gtest_trace_artifacts_hashed": gtest_artifacts,
            "custom_binary_isolated": isolated,
            "format": "flashinfer-trace-mlu-v1", "upstream_flashinfer_runner_supported": False}


def audit_gtest(index_path, config):
    from backfill_kernel_traces import classify_kernels, table
    from summarize import read_xml
    if os.name == "nt" and not str(index_path).startswith("\\\\?\\"):
        index_path = Path("\\\\?\\" + str(index_path.resolve()))
    index = read(index_path)
    run = index_path.parent
    cases = {case["case_id"]: case for case in read(run / index["manifest"])}
    if list(cases.values()) != config["cases"]:
        raise ValueError("GTest cases differ from cases.yaml")
    original = table(run / "labels.csv")
    labels = table(run / index["labels"])
    build = {name: checksum for checksum, name in re.findall(
        r"^([0-9a-f]{64})\s+(mluop_gtest|libmluops\.so\.1)\s*$", (run / "environment.txt").read_text(), re.M)}
    if len(build) != 2:
        raise ValueError("Missing GTest build fingerprints")
    count = 0
    xml_cache = {}
    for old, label in zip(original, labels):
        if {k: v for k, v in old.items() if k not in {"kernel_trace", "kernel_trace_source"}} != {
                k: v for k, v in label.items() if k not in {"kernel_trace", "kernel_trace_source"}}:
            raise ValueError("Original GTest timing fields changed")
        case = cases[label["case_id"]]
        base = run / "kernel-backfill" / ("card-" + label["physical_card"]) / label["case_id"]
        evidence = read(base / "evidence.json")
        if (evidence["case_sha256"] != digest(run / "cases" / case["case_path"])
                or evidence["build_sha256"] != build or evidence["case_id"] != label["case_id"]
                or str(evidence["physical_card"]) != label["physical_card"]):
            raise ValueError("GTest evidence identity mismatch")
        kernels, harness = classify_kernels(evidence["all_device_kernels"])
        if kernels != json.loads(label["kernel_trace"]) or kernels != evidence["kernels"] or harness != evidence["harness_kernels"]:
            raise ValueError("GTest kernel classification mismatch")
        timeline = Counter()
        for name, checksum in evidence["raw_files"].items():
            path = base / name
            if digest(path) != checksum:
                raise ValueError("GTest trace artifact changed")
            count += 1
            if path.parent.name == "timechart" and path.suffix == ".json":
                timeline.update(kernel_names(read(path)))
            if path.name == "case.xml":
                tests = read_xml(path)
                if set(tests) != {label["case_id"]} or not tests[label["case_id"]][0]:
                    raise ValueError("Isolated GTest correctness failed")
        if dict(timeline) != evidence["all_device_kernels"]:
            raise ValueError("GTest device timeline differs from evidence")
        means = []
        for batch in range(1, index["batch_records_per_label"] + 1):
            path = run / ("card-" + label["physical_card"]) / f"batch-{batch:02d}.xml"
            if path not in xml_cache:
                xml_cache[path] = read_xml(path)
            passed, props = xml_cache[path][label["case_id"]]
            if not passed:
                raise ValueError("Original GTest timing XML did not pass")
            means.append(float(props["hardware_time_mlu"]))
        if means != json.loads(label["batch_means_us"]) or statistics.median(means) != float(label["device_latency_us"]):
            raise ValueError("GTest label differs from original timing XML")
    return count


def main(operator):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("BENCH_WORKSPACE", REPO.parent)))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("migration-%Y%m%dT%H%M%SZ"))
    parser.add_argument("--verify", type=Path, help="Offline acceptance check of an existing run")
    parser.add_argument("--list", action="store_true", help="Validate and list cases without using hardware")
    parser.add_argument("--official-gtest-index", type=Path,
                        help="Reuse an accepted GTest run with identical cases and physical card")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(operator, args.verify.resolve()), indent=2))
        return 0
    config = config_for(operator)
    if args.list:
        print(json.dumps({"operator": operator.name, "cases": len(config["cases"]), "solutions": ["official", "custom"]}))
        return 0
    if args.device not in range(8) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("Use card 0-7 and a safe run ID")
    args.workspace = args.workspace.resolve()
    return evaluate(operator, args)
