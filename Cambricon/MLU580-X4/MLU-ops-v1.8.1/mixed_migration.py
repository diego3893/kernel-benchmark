"""Mixed DCN/MSDA operators: isolated BANG C matrix/vector kernels vs official MLU-OPS."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time
import uuid

from migration import ROOT, REPO, UPSTREAM, DeviceMonitor, wait_idle, digest, write, read, jsonl, measure, audit_gtest
from mixed_common import OPS, DCN_OPS, MSDA_OPS, dimensions
from backfill_kernel_traces import kernel_names

MATRIX_RE = re.compile(r"gemm|matmul|gemv", re.I)
VECTOR_RE = re.compile(r"gather|scatter|fill|zero|transpose|add|im2col|col2im|dcnbpdata", re.I)
OFFICIAL_VECTOR_ONLY = "official_vector_path"
REQUIRED_CUSTOM = {
    "dcn_forward": ["bench_dcn_gather", "bench_dcn_matmul"],
    "dcn_backward_data": ["bench_dcn_zero", "bench_dcn_matmul", "bench_dcn_scatter"],
    "dcn_backward_weight": ["bench_dcn_gather", "bench_dcn_matmul", "bench_dcn_bwd_bias"],
    "ms_deform_attn_forward": ["bench_msda_small_channel"],
    "ms_deform_attn_backward": ["bench_msda_zero", "bench_msda_backward_fast"],
}
INPUT_NAMES = {
    "dcn_forward": ["input", "offset", "mask", "weight", "bias"],
    "dcn_backward_data": ["input", "offset", "weight", "grad_output"],
    "dcn_backward_weight": ["input", "offset", "mask", "grad_output"],
    "ms_deform_attn_forward": ["value", "spatial_shapes", "level_start_index", "sampling_loc", "attn_weight"],
    "ms_deform_attn_backward": ["value", "spatial_shapes", "level_start_index", "sampling_loc", "attn_weight", "grad_output"],
}
OUTPUT_NAMES = {
    "dcn_forward": ["output"],
    "dcn_backward_data": ["grad_input", "grad_offset"],
    "dcn_backward_weight": ["grad_weight", "grad_bias"],
    "ms_deform_attn_forward": ["output"],
    "ms_deform_attn_backward": ["grad_value", "grad_sampling_loc", "grad_attn_weight"],
}
INPUT_DTYPES = {
    "dcn_forward": ["float32"] * 5,
    "dcn_backward_data": ["float32"] * 4,
    "dcn_backward_weight": ["float32"] * 4,
    "ms_deform_attn_forward": ["float32", "int32", "int32", "float32", "float32"],
    "ms_deform_attn_backward": ["float32", "int32", "int32", "float32", "float32", "float32"],
}


def config_for(operator):
    import yaml
    config = yaml.safe_load((operator / "cases.yaml").read_text(encoding="utf-8"))
    if config["operator"] != operator.name or operator.name not in OPS or not config["cases"]:
        raise ValueError("Invalid mixed suite")
    role = OPS.index(operator.name)
    if int(config.get("role", -1)) != role:
        raise ValueError("Wrong mixed operator role")
    if len({c["case_id"] for c in config["cases"]}) != len(config["cases"]):
        raise ValueError("Duplicate case IDs")
    original = read(operator / "cases.json")
    if len(original) != len(config["cases"]):
        raise ValueError("Mixed cases differ from immutable cases.json")
    for case, old in zip(config["cases"], original):
        if any(key not in case for key in old) or any(case[key] != old[key] for key in old):
            raise ValueError("Immutable case fields changed")
        if set(case) - set(old) - {"input_distribution"}:
            raise ValueError("Unexpected extra case field")
        path = Path(case["case_path"])
        if path.is_absolute() or ".." in path.parts or path.parts[0] != operator.name or path.suffix != ".prototxt":
            raise ValueError("Unsafe sparse case path")
        if not (ROOT / "cases" / path).is_file():
            raise ValueError("Missing Prototxt case")
        dims = dimensions(case, role)
        if operator.name in DCN_OPS:
            params = next(iter(case["parameters"].values()))
            if (int(params["dimnb"]) != 4 or list(map(int, params["pad"])) != [1, 1, 1, 1]
                    or list(map(int, params["stride"])) != [1, 1]
                    or list(map(int, params["dilation"])) != [1, 1]
                    or int(params["im2col_step"]) != 1
                    or params["compute_type"] != "DTYPE_FLOAT"):
                raise ValueError("Unsupported DCN parameter scope")
            if len(case["input_shapes"]) + len(case["output_shapes"]) != 6:
                raise ValueError("Unexpected DCN tensor count")
        else:
            if int(dims["im2col_step"]) != 1:
                raise ValueError("Only im2col_step=1 is supported")
            if operator.name == "ms_deform_attn_forward":
                if case.get("input_dtypes") != ["fp32", "int32", "int32", "fp32", "fp32"] or case.get("output_dtypes") != ["fp32"]:
                    raise ValueError("Unexpected MSDA forward dtypes")
            else:
                if [item["dtype"] for item in case["inputs"]] != ["fp32", "int32", "int32", "fp32", "fp32", "fp32"]:
                    raise ValueError("Unexpected MSDA backward input dtypes")
                if any(item["dtype"] != "fp32" for item in case["outputs"]):
                    raise ValueError("Unexpected MSDA backward output dtypes")
    return config


def _uniform(shape, seed, low, high):
    import torch
    return torch.empty(shape, dtype=torch.float32).uniform_(float(low), float(high), generator=torch.Generator().manual_seed(int(seed))).contiguous()


def inputs_for(operator, case):
    import torch
    name = operator.name
    if name in DCN_OPS:
        dist = case.get("input_distribution", {"uniform": [0.125, 0.875], "seed": 23})
        low, high = dist["uniform"]
        seed = int(dist["seed"])
        return [_uniform(shape, seed, low, high) for shape in case["input_shapes"]]
    shapes = case["input_shapes"]
    if name == "ms_deform_attn_forward":
        dist = case["input_distribution"]
        levels = shapes[1][0]
        text = (ROOT / "cases" / case["case_path"]).read_text(encoding="utf-8")
        ints = list(map(int, re.findall(r"value_l:\s*(-?\d+)", text)))
        spatial = torch.tensor(case["spatial_shapes_hw"], dtype=torch.int32).reshape(shapes[1])
        level_start = torch.tensor(case["level_start_index"], dtype=torch.int32).reshape(shapes[2])
        if len(ints) != levels*3 or ints != list(spatial.reshape(-1).tolist())+list(level_start.tolist()):
            raise ValueError("MSDA forward metadata differs from Prototxt")
        v_seed, v_low, v_high = dist["value"]
        l_seed, l_low, l_high = dist["locations"]
        w_seed, w_low, w_high = dist["weights_unnormalized"]
        return [
            _uniform(shapes[0], v_seed, v_low, v_high),
            spatial.contiguous(),
            level_start.contiguous(),
            _uniform(shapes[3], l_seed, l_low, l_high),
            _uniform(shapes[4], w_seed, w_low, w_high),
        ]
    dist = case["input_distribution"]
    levels = shapes[1][0]
    text = (ROOT / "cases" / case["case_path"]).read_text(encoding="utf-8")
    ints = list(map(int, re.findall(r"value_i:\s*(-?\d+)", text)))
    if len(ints) != levels*3:
        raise ValueError("MSDA backward metadata count mismatch")
    spatial = torch.tensor(ints[:levels*2], dtype=torch.int32).reshape(shapes[1])
    level_start = torch.tensor(ints[levels*2:], dtype=torch.int32).reshape(shapes[2])
    def make(key):
        seed, low, high = dist[key]["seed"], dist[key]["uniform"][0], dist[key]["uniform"][1]
        return seed, low, high
    v_seed, v_low, v_high = make("value")
    l_seed, l_low, l_high = make("sampling_loc")
    w_seed, w_low, w_high = make("attn_weight")
    g_seed, g_low, g_high = make("grad_output")
    return [
        _uniform(shapes[0], v_seed, v_low, v_high),
        spatial.contiguous(),
        level_start.contiguous(),
        _uniform(shapes[3], l_seed, l_low, l_high),
        _uniform(shapes[4], w_seed, w_low, w_high),
        _uniform(shapes[5], g_seed, g_low, g_high),
    ]


def reference(operator):
    spec = importlib.util.spec_from_file_location(operator.name + "_reference", operator / "torch_/ref.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def implementation_fingerprint(operator):
    paths = [operator/"mlu_/kernel.mlu", operator/"mlu_/adapter.py",
             operator/"official_/kernel.cpp", operator/"official_/adapter.py"]
    paths += [ROOT/name for name in ["dcn_official.h", "msda_official.h",
                                      "mixed_common.py", "mixed_custom_runtime.py",
                                      "mixed_official_runtime.py", "mixed_migration.py"]]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def build_commands(operator, workspace):
    source = Path(os.environ.get("MLUOPS_SOURCE", workspace/"mlu-ops-v1.8.1"))
    upstream = workspace/".checks/mlu-ops-v1.8.1-configure"
    target = workspace/"build/migration"/operator.name
    sdk = Path(os.environ["NEUWARE_HOME"])
    flags = ["cncc", "--bang-mlu-arch=mtp_613", "-O3", "-shared", "-fPIC", "-std=c++14"]
    if os.environ.get("CAMBRICON_GCC_TOOLCHAIN"):
        flags.append("--gcc-toolchain="+os.environ["CAMBRICON_GCC_TOOLCHAIN"])
    return {
        "custom": flags+[str(operator/"mlu_/kernel.mlu"), "-lcnrt", "-I"+str(source), "-lcndrv", "-o", str(target/"custom.so")],
        "official": flags+[str(operator/"official_/kernel.cpp"), "-I"+str(source), "-I"+str(sdk/"include"),
                           "-L"+str(sdk/"lib64"), "-L"+str(upstream/"lib"), "-lmluops", "-lcnrt",
                           "-o", str(target/"official.so")],
    }


def build(operator, workspace):
    from migration import isolation_report
    source = Path(os.environ.get("MLUOPS_SOURCE", workspace/"mlu-ops-v1.8.1"))
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError("Wrong upstream commit")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"], check=True)
    upstream = workspace/".checks/mlu-ops-v1.8.1-configure"
    target = workspace/"build/migration"/operator.name
    target.mkdir(parents=True, exist_ok=True)
    commands = build_commands(operator, workspace)
    with (target/"build.log").open("w") as log:
        for command in commands.values():
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    metadata = {
        "binary_layout": "isolated-mixed-v1", "commands": commands,
        "library_sha256": {v: digest(target/(v+".so")) for v in commands},
        "upstream_commit": revision, "upstream_library_sha256": digest(upstream/"lib/libmluops.so.1"),
        "source_sha256": implementation_fingerprint(operator),
        "isolation": isolation_report(target/"custom.so"),
        "custom_matrix_backend": ("BANG C FP32 __bang_matmul" if operator.name in DCN_OPS else
                                  "BANG C small-channel" if operator.name.endswith("forward") else "BANG C __bang_conv"),
        "custom_vector_backend": "BANG C gather/scatter/zero/bias",
        "matrix_tile": {"M": 16, "N": 64, "K": 64} if operator.name in DCN_OPS else None,
        "cncc_version": subprocess.check_output(["cncc", "--version"], text=True).strip(),
    }
    write(target/"build.json", metadata)
    return target/"custom.so", metadata


class Native:
    def __init__(self, library, case, role):
        self.library, self.case, self.role, self.loaded = library, case, role, {}

    def launch(self, selector, tensors, outputs):
        if selector not in (0, 1):
            raise ValueError("Invalid solution")
        if selector not in self.loaded:
            from mixed_common import DcnNative, MsdaNative
            base = DcnNative if self.role < 3 else MsdaNative
            native_role = self.role if self.role < 3 else self.role - 3
            prefix = "bench_official" if selector == 0 else "bench_custom"
            filename = "official.so" if selector == 0 else "custom.so"
            class Bound(base):
                pass
            Bound.prefix = prefix
            Bound.filename = filename
            self.loaded[selector] = Bound(self.library.with_name(filename), self.case, native_role)
        self.loaded[selector].launch(tensors, outputs)

    def close(self):
        for value in self.loaded.values():
            value.close()
        self.loaded.clear()


def collect_dispatch(document, marker, operator_name, solution, isolated=False):
    events = document["traceEvents"]
    ranges = [e for e in events if e.get("name") == marker and e.get("cat") == "user_annotation" and e.get("ph") == "X"]
    if len(ranges) != 1:
        raise ValueError("Missing unique trace marker")
    w = ranges[0]
    names = dict(kernel_names({"traceEvents": [e for e in events if w["ts"] <= e.get("ts", -1) <= w["ts"]+w["dur"]]}))
    if not names:
        raise ValueError("No device kernels in mixed trace")
    matrix = any(MATRIX_RE.search(name) for name in names)
    vector = any(VECTOR_RE.search(name) for name in names)
    if solution == "custom":
        if not all("bench_" in name for name in names):
            raise ValueError("Non-custom kernel in custom solution")
        required = REQUIRED_CUSTOM[operator_name]
        if not all(any(req in name for name in names) for req in required):
            raise ValueError(f"Missing custom kernels for {operator_name}: {names}")
        if operator_name in DCN_OPS and (not matrix or not vector):
            raise ValueError(f"Custom mixed matrix/vector dispatch not established: {names}")
        if not all("bench_" in name for name in names):
            raise ValueError("Non-custom kernel in isolated solution")
        return names
    if operator_name in DCN_OPS:
        if not matrix or not vector:
            raise ValueError(f"Official DCN matrix/vector dispatch not established: {names}")
    elif operator_name == "ms_deform_attn_backward":
        if not any("MsDeformAttnBackwardFastKernel" in name for name in names):
            raise ValueError(f"Official MSDA backward fast kernel missing: {names}")
    else:
        if not any("MsDeformAttnForwardSmallChannel" in name or "MsDeformAttnForward" in name for name in names):
            raise ValueError(f"Official MSDA forward kernel missing: {names}")
    return names


def dispatch_classification(operator_name, solution, names):
    if operator_name == "ms_deform_attn_forward" and solution == "official":
        return OFFICIAL_VECTOR_ONLY
    if operator_name == "ms_deform_attn_forward":
        return "custom_vector_path"
    return "matrix+vector"


def definition_for(operator, role):
    name = operator.name+"_fp32"
    dcn = {
        "N": "var", "HI": "var", "WI": "var", "CI": "var", "HO": "var", "WO": "var",
        "CO": "var", "KH": "var", "KW": "var", "CI_G": "var", "OFF": "var", "MASK": "var",
    }
    msda = dict(B= "var", KEYS="var", HEADS="var", CHANNELS="var", LEVELS="var", QUERIES="var", POINTS="var")
    if operator.name in DCN_OPS:
        axes = {k: {"type": "var"} for k in dcn}
        inputs = {
            "input": {"shape": ["N", "HI", "WI", "CI"], "dtype": "float32"},
            "offset": {"shape": ["N", "HO", "WO", "OFF"], "dtype": "float32"},
        }
        outputs = {}
        if role == 0:
            inputs.update({
                "mask": {"shape": ["N", "HO", "WO", "MASK"], "dtype": "float32"},
                "weight": {"shape": ["CO", "KH", "KW", "CI_G"], "dtype": "float32"},
                "bias": {"shape": ["CO"], "dtype": "float32"},
            })
            outputs["output"] = {"shape": ["N", "HO", "WO", "CO"], "dtype": "float32"}
        elif role == 1:
            inputs.update({
                "weight": {"shape": ["CO", "KH", "KW", "CI_G"], "dtype": "float32"},
                "grad_output": {"shape": ["N", "HO", "WO", "CO"], "dtype": "float32"},
            })
            outputs.update({
                "grad_input": {"shape": ["N", "HI", "WI", "CI"], "dtype": "float32"},
                "grad_offset": {"shape": ["N", "HO", "WO", "OFF"], "dtype": "float32"},
            })
        else:
            inputs.update({
                "mask": {"shape": ["N", "HO", "WO", "MASK"], "dtype": "float32"},
                "grad_output": {"shape": ["N", "HO", "WO", "CO"], "dtype": "float32"},
            })
            outputs.update({
                "grad_weight": {"shape": ["CO", "KH", "KW", "CI_G"], "dtype": "float32"},
                "grad_bias": {"shape": ["CO"], "dtype": "float32"},
            })
        return {
            "name": name, "op_type": operator.name, "tags": ["compute:matrix+vector"],
            "axes": axes, "reference": (operator/"torch_/ref.py").read_text(encoding="utf-8"),
            "inputs": inputs, "outputs": outputs,
            "mlu_extension": {"host_inputs": [], "scope": "FP32 4D DCN; pad=[1,1,1,1], stride=[1,1], dilation=[1,1], im2col_step=1"},
        }
    axes = {k: {"type": "var"} for k in msda}
    axes["TWO"] = {"type": "const", "value": 2}
    inputs = {
        "value": {"shape": ["B", "KEYS", "HEADS", "CHANNELS"], "dtype": "float32"},
        "spatial_shapes": {"shape": ["LEVELS", "TWO"], "dtype": "int32"},
        "level_start_index": {"shape": ["LEVELS"], "dtype": "int32"},
        "sampling_loc": {"shape": ["B", "QUERIES", "HEADS", "LEVELS", "POINTS", "TWO"], "dtype": "float32"},
        "attn_weight": {"shape": ["B", "QUERIES", "HEADS", "LEVELS", "POINTS"], "dtype": "float32"},
    }
    if role == 3:
        outputs = {"output": {"shape": ["B", "QUERIES", "HEADS", "CHANNELS"], "dtype": "float32"}}
    else:
        inputs["grad_output"] = {"shape": ["B", "QUERIES", "HEADS", "CHANNELS"], "dtype": "float32"}
        outputs = {
            "grad_value": {"shape": ["B", "KEYS", "HEADS", "CHANNELS"], "dtype": "float32"},
            "grad_sampling_loc": {"shape": ["B", "QUERIES", "HEADS", "LEVELS", "POINTS", "TWO"], "dtype": "float32"},
            "grad_attn_weight": {"shape": ["B", "QUERIES", "HEADS", "LEVELS", "POINTS"], "dtype": "float32"},
        }
    return {
        "name": name, "op_type": operator.name, "tags": ["compute:matrix+vector"],
        "axes": axes, "reference": (operator/"torch_/ref.py").read_text(encoding="utf-8"),
        "inputs": inputs, "outputs": outputs,
        "mlu_extension": {"host_inputs": [], "scope": "FP32 MS deformable attention; im2col_step=1"},
    }


def workload_axes(operator, role, case):
    d = dimensions(case, role)
    if operator.name in DCN_OPS:
        return {"N": d["N"], "HI": d["hi"], "WI": d["wi"], "CI": d["ci"], "HO": d["ho"], "WO": d["wo"],
                "CO": d["co"], "KH": d["kh"], "KW": d["kw"], "CI_G": d["ci_pg"],
                "OFF": d["offset_channels"], "MASK": d["mask_channels"]}
    return {"B": d["B"], "KEYS": d["S"], "HEADS": d["H"], "CHANNELS": d["C"],
            "LEVELS": d["L"], "QUERIES": d["Q"], "POINTS": d["P"]}


def stage_gtest_inputs(config, target):
    target.mkdir(parents=True, exist_ok=True)
    for case in config["cases"]:
        relative = Path(case["case_path"])
        original = ROOT / "cases" / relative
        # The original four suites predate case_sha256 in cases.json.
        expected = case.get("case_sha256")
        if expected is not None and digest(original) != expected:
            raise ValueError("YAML/Prototxt fingerprint mismatch")
        staged = target / relative
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(original.read_bytes())
    write(target / "manifest.json", config["cases"])


def evaluate(operator, args):
    config = config_for(operator)
    output = operator / "results" / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    monitor = None
    try:
        if os.environ.get("MLU_VISIBLE_DEVICES") != str(args.device):
            raise ValueError("Set exactly the selected physical card in MLU_VISIBLE_DEVICES")
        write(output / "config.json", config)
        (output / "cases.yaml").write_bytes((operator / "cases.yaml").read_bytes())
        for i in range(3):
            wait_idle(args.device, output / f"idle-before-{i}.log")
            time.sleep(1)
        library, metadata = build(operator, args.workspace)
        write(output / "build.json", metadata)
        write(output / "custom-isolation.json", metadata["isolation"])
        (output / "build.log").write_bytes(library.with_name("build.log").read_bytes())
        import benchmark
        job = benchmark.Job("mluops", operator)
        if args.official_gtest_index:
            index = args.official_gtest_index.resolve()
            old = read(index)
            if read(index.parent / old["manifest"]) != config["cases"] or list(map(int, old["physical_cards"])) != [args.device]:
                raise ValueError("Reused GTest identity mismatch")
        else:
            target = args.workspace / "build/migration" / operator.name / ("gtest-inputs-" + args.run_id)
            stage_gtest_inputs(config, target)
            env = dict(os.environ, BENCH_WORKSPACE=str(args.workspace), CASE_DIR=str(target), CASE_MANIFEST=str(target/"manifest.json"))
            benchmark.run_job(job, "mlu580-x4", args.run_id+"-gtest", [args.device], config["cases"], env)
            index = operator / "results" / (args.run_id+"-gtest") / "index.json"
        write(output / "official-gtest.json", {"index": os.path.relpath(index, output).replace(os.sep, "/"), "sha256": digest(index)})
        wait_idle(args.device, output / "idle-after-gtest.log")
        monitor = DeviceMonitor(args.device, output / "device-monitor.jsonl")
        monitor.start()
        import torch
        import torch_mlu
        from safetensors.torch import save_file
        ref = reference(operator)
        role, protocol = int(config["role"]), config["protocol"]
        environment = {"hardware": torch.mlu.get_device_name(), "libs": {"torch": torch.__version__, "torch_mlu": torch_mlu.__version__, "mlu_ops": "1.8.1"}}
        write(output / "environment.json", {**environment, "physical_card": args.device, "protocol": protocol, "pid": os.getpid()})
        labels, observations, traces, workloads = [], [], [], []
        definition = definition_for(operator, role)
        write(output / "definitions" / (definition["name"]+".json"), definition)
        trace_jobs = []
        input_names, output_names = INPUT_NAMES[operator.name], OUTPUT_NAMES[operator.name]
        input_dtypes = INPUT_DTYPES[operator.name]
        for case in config["cases"]:
            monitor.check()
            tensors = inputs_for(operator, case)
            blob = output / "blob" / (case["case_id"]+".safetensors")
            blob.parent.mkdir(exist_ok=True)
            save_file(dict(zip(input_names, tensors)), str(blob))
            axes = workload_axes(operator, role, case)
            workload = {
                "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, operator.name+":"+case["case_id"]+":"+digest(blob))),
                "axes": axes,
                "inputs": {name: {"type": "safetensors", "path": blob.relative_to(output).as_posix(), "tensor_key": name} for name in input_names},
            }
            workloads.append({"definition": definition["name"], "workload": workload, "solution": None, "evaluation": None})
            output_placeholders = [torch.empty(shape, dtype=torch.float32) for shape in case["output_shapes"]]
            for placeholder in output_placeholders:
                placeholder.zero_()
            expected = ref(*tensors, *output_placeholders)
            if not isinstance(expected, (tuple, list)):
                expected = [expected]
            expected = list(expected)
            device_inputs = [t.to("mlu") for t in tensors]
            device_outputs = [torch.empty(shape, device="mlu", dtype=placeholder.dtype) for shape, placeholder in zip(case["output_shapes"], expected)]
            native = Native(library, case, role)
            reference_means = measure(lambda: ref(*device_inputs, *device_outputs), protocol)
            for selector, solution in enumerate(["official", "custom"]):
                call = lambda selector=selector: native.launch(selector, device_inputs, device_outputs)
                call()
                torch.mlu.synchronize()
                absolute, relative = 0.0, 0.0
                for device_out, cpu_out in zip(device_outputs, expected):
                    actual = device_out.cpu()
                    torch.testing.assert_close(actual, cpu_out, atol=protocol["atol"], rtol=protocol["rtol"])
                    error = (actual-cpu_out).abs()
                    absolute = max(absolute, error.max().item())
                    relative = max(relative, (error/cpu_out.abs().clamp_min(1e-30)).max().item())
                means = measure(call, protocol)
                solution_id = operator.name+"_"+solution+"_mlu580"
                row = {
                    "case_id": case["case_id"], "operator": operator.name, "solution": solution,
                    "solution_id": solution_id, "definition": definition["name"], "physical_card": args.device,
                    "device_latency_us": statistics.median(means), "device_mean_latency_us": statistics.mean(means),
                    "batch_means_us": means, "reference_batch_means_us": reference_means,
                    "reference_latency_us": statistics.mean(reference_means),
                    "max_absolute_error": absolute, "max_relative_error": relative,
                    "correctness": "passed", "workload": workload,
                }
                labels.append(row)
                for i, value in enumerate(means, 1):
                    observations.append({"case_id": case["case_id"], "solution": solution, "batch": i,
                                         "calls": protocol["calls_per_batch"], "device_mean_us": value,
                                         "reference_mean_us": reference_means[i-1], "correctness": "passed"})
                trace_jobs.append((case, solution, selector))
                print(f"PASSED {case['case_id']} {solution} {statistics.median(means):.4f} us", flush=True)
            native.close()
        jsonl(output/"observations.jsonl", observations)
        jsonl(output/"workloads.jsonl", workloads)
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1]
        with torch.profiler.profile(activities=activities) as profiler:
            for case, solution, selector in trace_jobs:
                tensors = inputs_for(operator, case)
                device_inputs = [t.to("mlu") for t in tensors]
                device_outputs = [torch.empty(shape, device="mlu", dtype=tensors[0].dtype) for shape in case["output_shapes"]]
                native = Native(library, case, role)
                torch.mlu.synchronize()
                with torch.profiler.record_function("mixed:"+case["case_id"]+":"+solution):
                    native.launch(selector, device_inputs, device_outputs)
                    torch.mlu.synchronize()
                native.close()
        profiler.export_chrome_trace(str(output/"dispatch.chrome.json"))
        document = read(output/"dispatch.chrome.json")
        for row in labels:
            names = collect_dispatch(document, "mixed:"+row["case_id"]+":"+row["solution"],
                                     operator.name, row["solution"], True)
            row["kernel_trace"] = names
            row["kernel_trace_source"] = "pytorch_mlu_activity"
            row["dispatch_classification"] = dispatch_classification(operator.name, row["solution"], names)
            traces.append({
                "definition": definition["name"], "solution": row["solution_id"], "workload": row["workload"],
                "evaluation": {
                    "status": "PASSED", "log": "CPU reference and independent mixed-kernel dispatch passed; "+row["case_id"],
                    "correctness": {"max_absolute_error": row["max_absolute_error"], "max_relative_error": row["max_relative_error"]},
                    "performance": {"latency_ms": row["device_mean_latency_us"]/1000,
                                    "reference_latency_ms": row["reference_latency_us"]/1000,
                                    "speedup_factor": row["reference_latency_us"]/row["device_mean_latency_us"]},
                    "environment": environment, "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            })
        jsonl(output/"labels.jsonl", labels)
        jsonl(output/"traces.jsonl", traces)
        for selector, solution in enumerate(["official", "custom"]):
            folder = "mlu_" if selector else "official_"
            header = ("dcn_" if operator.name in DCN_OPS else "msda_") + "official.h"
            paths = [operator/folder/("kernel.mlu" if selector else "kernel.cpp"), operator/folder/"adapter.py",
                     *([ROOT/header] if not selector else []), ROOT/("mixed_"+solution+"_runtime.py"), ROOT/"mixed_common.py"]
            write(output/"solutions"/(operator.name+"_"+solution+"_mlu580.json"), {
                "name": operator.name+"_"+solution+"_mlu580", "definition": definition["name"],
                "author": "Cambricon" if selector == 0 else "kernel-benchmark",
                "spec": {"language": "python", "target_hardware": ["CAMBRICON_MLU580_X4"],
                         "entry_point": operator.name+"/"+folder+"/adapter.py::run",
                         "destination_passing_style": True,
                         "dependencies": ["CNToolkit"]+([ ] if selector else ["MLU-OPS==1.8.1"])},
                "sources": [{"path": p.relative_to(ROOT).as_posix(), "content": p.read_text(encoding="utf-8")} for p in paths],
                "mlu_extension": {"backend": metadata["custom_matrix_backend"] if selector else "MLU-OPS API",
                                  "build_command": metadata["commands"][solution],
                                  "library_sha256": metadata["library_sha256"][solution],
                                  "upstream_runner_supported": False},
            })
        monitor.stop()
        monitor.check()
        write(output/"protocol.json", {**protocol, "timing_method": "mlu_graph_events",
                                       "latency_ms_statistic": "mean_of_batch_means",
                                       "device_latency_us_statistic": "median_of_batch_means",
                                       "refresh_cache": False, "allocation_in_timing": False})
        write(output/"artifacts.sha256.json", {p.relative_to(output).as_posix(): digest(p) for p in output.rglob("*") if p.is_file()})
        report = verify(operator, output)
        write(output/"acceptance.json", report)
        write(operator/"migration.json", {
            "status": "accepted", "run_id": args.run_id,
            "implementation_sha256": implementation_fingerprint(operator),
            "index": f"results/{args.run_id}/acceptance.json",
            "labels": f"results/{args.run_id}/labels.jsonl",
            "traces": f"results/{args.run_id}/traces.jsonl",
        })
        return 0
    except Exception as error:
        write(output/"failure.json", {"status": "FAILED", "error": repr(error)})
        raise
    finally:
        if monitor and monitor.thread.is_alive():
            monitor.stop()


def verify(operator, output):
    config = read(output/"config.json")
    def rows(name):
        return [json.loads(line) for line in (output/name).read_text(encoding="utf-8").splitlines()]
    hashes = read(output/"artifacts.sha256.json")
    for name, value in hashes.items():
        if Path(name).is_absolute() or ".." in Path(name).parts or digest(output/name) != value:
            raise ValueError("Artifact hash mismatch")
    labels, observations, traces = rows("labels.jsonl"), rows("observations.jsonl"), rows("traces.jsonl")
    expected_grid = {(c["case_id"], s) for c in config["cases"] for s in ("official", "custom")}
    if ({(r["case_id"], r["solution"]) for r in labels} != expected_grid or len(labels) != len(expected_grid)
            or len(observations) != len(labels)*5 or len(traces) != len(labels)):
        raise ValueError("Incomplete mixed result grid")
    build_info = read(output/"build.json")
    isolated = build_info.get("binary_layout") == "isolated-mixed-v1"
    if isolated:
        evidence = read(output/"custom-isolation.json")
        if evidence != build_info["isolation"] or evidence["status"] != "PASSED" or evidence["forbidden_imports"]:
            raise ValueError("Isolation evidence failed")
        if any(re.search(r"mluops|cnnl|libtorch|libaten", name, re.I) for name in evidence["needed"]):
            raise ValueError("Forbidden dependency")
        if re.search(r"\b(?:mluOp|cnnl)[A-Za-z0-9_]*", evidence["dynamic_symbols"]):
            raise ValueError("Forbidden symbol")
    document = read(output/"dispatch.chrome.json")
    role = int(config["role"])
    mixed_count, vector_only_count = 0, 0
    for row, trace in zip(labels, traces):
        matches = [o for o in observations if (o["case_id"], o["solution"]) == (row["case_id"], row["solution"])]
        means = [o["device_mean_us"] for o in matches]
        if len(means) != 5 or statistics.median(means) != row["device_latency_us"] or statistics.mean(means) != row["device_mean_latency_us"]:
            raise ValueError("Timing inconsistency")
        if ({o["batch"] for o in matches} != set(range(1, 6))
                or any(o["calls"] != 100 or o["correctness"] != "passed" or not math.isfinite(o["device_mean_us"]) or o["device_mean_us"] <= 0 for o in matches)):
            raise ValueError("Invalid batch protocol")
        names = collect_dispatch(document, "mixed:"+row["case_id"]+":"+row["solution"], operator.name, row["solution"], isolated)
        if names != row["kernel_trace"]:
            raise ValueError("Mixed dispatch mismatch")
        classification = dispatch_classification(operator.name, row["solution"], names)
        if classification != row["dispatch_classification"]:
            raise ValueError("Mixed dispatch classification mismatch")
        if classification == "matrix+vector":
            mixed_count += 1
        else:
            if operator.name != "ms_deform_attn_forward":
                raise ValueError("Unexpected vector-only classification")
            vector_only_count += int(row["solution"] == "official")
        if (trace["workload"] != row["workload"] or trace["solution"] != row["solution_id"]
                or trace["evaluation"]["performance"]["latency_ms"] != statistics.mean(means)/1000):
            raise ValueError("Trace link mismatch")
        if trace["evaluation"]["status"] != "PASSED" or row["correctness"] != "passed":
            raise ValueError("Incorrect solution status")
        if not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("max_absolute_error", "max_relative_error")):
            raise ValueError("Invalid error metrics")
        if row["max_absolute_error"] > config["protocol"]["atol"] and row["max_relative_error"] > config["protocol"]["rtol"]:
            raise ValueError("Numerical check failed")
        solution = read(output/"solutions"/(row["solution_id"]+".json"))
        definition = read(output/"definitions"/(row["definition"]+".json"))
        if trace["definition"] != definition["name"] or solution["definition"] != definition["name"]:
            raise ValueError("Definition linkage mismatch")
        if isolated and row["solution"] == "custom":
            if solution["spec"]["dependencies"] != ["CNToolkit"] or any(
                    re.search(r"cnnl|mluOp|mixed_official|dcn_official|msda_official|official\.so", source["content"])
                    for source in solution["sources"]):
                raise ValueError("Official code leaked into custom bundle")
        blobs = {desc["path"] for desc in row["workload"]["inputs"].values()}
        if len(blobs) != 1:
            raise ValueError("Expected one immutable tensor bundle")
        blob = next(iter(blobs))
        if blob not in hashes:
            raise ValueError("Input bundle is not hashed")
        with (output/blob).open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
        case = next(c for c in config["cases"] if c["case_id"] == row["case_id"])
        shapes = dict(zip(INPUT_NAMES[operator.name], case["input_shapes"]))
        dtype_codes = {"float32": "F32", "int32": "I32"}
        for name, shape in shapes.items():
            idx = INPUT_NAMES[operator.name].index(name)
            if header[name]["shape"] != shape or header[name]["dtype"] != dtype_codes[INPUT_DTYPES[operator.name][idx]]:
                raise ValueError("Input shape/dtype mismatch")
        if row["workload"]["axes"] != workload_axes(operator, role, case):
            raise ValueError("Workload axes mismatch")
    samples = rows("device-monitor.jsonl")
    if not samples or any(s["foreign_on_test_card"] for s in samples):
        raise ValueError("Device monitor invalid")
    g = read(output/"official-gtest.json")
    index = (output/g["index"]).resolve()
    if digest(index) != g["sha256"]:
        raise ValueError("GTest index changed")
    count = audit_gtest(index, config)
    return {
        "status": "PASSED", "operator": operator.name, "cases": len(config["cases"]),
        "labels": len(labels), "batch_records": len(observations), "traces": len(traces),
        "mixed_dispatch_labels": mixed_count, "official_vector_only_labels": vector_only_count,
        "gtest_trace_artifacts_hashed": count, "monitor_samples": len(samples),
        "foreign_process_samples": 0, "custom_binary_isolated": isolated,
        "custom_matrix_backend": build_info["custom_matrix_backend"],
        "custom_vector_backend": build_info["custom_vector_backend"],
        "upstream_flashinfer_runner_supported": False,
    }


def main(operator):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("BENCH_WORKSPACE", REPO.parent)))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("mixed-%Y%m%dT%H%M%SZ"))
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--official-gtest-index", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(operator, args.verify.resolve()), indent=2))
        return 0
    config = config_for(operator)
    if args.list:
        print(json.dumps({"operator": operator.name, "cases": len(config["cases"]), "compute": "matrix+vector"}))
        return 0
    if args.device not in range(8) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("Invalid card or run ID")
    args.workspace = args.workspace.resolve()
    return evaluate(operator, args)
