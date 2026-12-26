#!/usr/bin/env python3
"""Measure FlagGems CUDA dispatch with CUDA events and retain per-case kernel traces."""

import argparse
import json
import time
from pathlib import Path

import flag_gems
import torch


def tensors(case):
    m, n, k, batch = (case[key] for key in ("m", "n", "k", "batch_count"))
    prefix = () if batch == 1 else (batch,)
    dtype = {"f16": torch.float16, "bf16": torch.bfloat16}[case["dtype"]]
    generator = torch.Generator(device="cuda").manual_seed(23)
    a = torch.empty((*prefix, m, k), dtype=dtype, device="cuda").uniform_(-1, 1, generator=generator)
    b = torch.empty((*prefix, n, k), dtype=dtype, device="cuda").uniform_(-1, 1, generator=generator)
    return a, b.transpose(-1, -2)


def measure(case, batch_count, calls):
    a, b = tensors(case)
    op = getattr(torch, case["operation"])
    reference = op(a, b)
    torch.cuda.synchronize()
    with flag_gems.use_gems(include=[case["operation"]]):
        result = op(a, b)
        tol = {"f16": (0.02, 0.03), "bf16": (0.04, 0.12)}[case["dtype"]]
        torch.testing.assert_close(result, reference, rtol=tol[0], atol=tol[1])
        max_error = (result.float() - reference.float()).abs().max().item()
        for _ in range(50):
            op(a, b)
        torch.cuda.synchronize()

        captured_calls = 10
        if calls % captured_calls:
            raise ValueError("calls must be a multiple of 10")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(captured_calls):
                captured_output = op(a, b)
        graph.replay()
        torch.cuda.synchronize()
        for batch in range(1, batch_count + 1):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin = time.time()
            start.record()
            for _ in range(calls // captured_calls):
                graph.replay()
            stop.record()
            stop.synchronize()
            yield {"case_id": case["case_id"], "batch": batch, "begin": begin, "end": time.time(),
                   "mean_us": start.elapsed_time(stop) * 1000 / calls, "correctness": "passed",
                   "max_abs_error": max_error,
                   "output_strides": list(captured_output.stride()), "calls": calls}


def collect_dispatch(selected, output):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        for case in selected:
            a, b = tensors(case)
            torch.cuda.synchronize()
            with flag_gems.use_gems(include=[case["operation"]]):
                with torch.profiler.record_function("bench_case:" + case["case_id"]):
                    getattr(torch, case["operation"])(a, b)
                    torch.cuda.synchronize()
    raw = prof.events()
    cuda = sorted((event.time_range.start, event.name) for event in raw
                  if event.device_type == torch.autograd.DeviceType.CUDA and not event.name.startswith("bench_case:"))
    dispatch = {}
    for event in raw:
        if event.name.startswith("bench_case:"):
            dispatch[event.name.removeprefix("bench_case:")] = list(dict.fromkeys(
                name for start, name in cuda if event.time_range.start <= start <= event.time_range.end))
    prof.export_chrome_trace(str(output / "dispatch.chrome.json"))
    (output / "dispatch.json").write_text(json.dumps(dispatch, indent=2) + "\n", encoding="utf-8")
    missing = [identifier for identifier, names in dispatch.items() if not names]
    if len(dispatch) != len(selected) or missing:
        print(f"Missing dispatch traces for {missing}", flush=True)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0)
    assert flag_gems.vendor_name == "nvidia"
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    selected = [case for case in json.loads(args.cases.read_text()) if case["library"] == "flaggems"]
    print(f"{torch.cuda.get_device_name()} PyTorch={torch.__version__} FlagGems={flag_gems.__file__}", flush=True)
    failed = False
    passed = []
    with (args.output / "observations.jsonl").open("w", buffering=1, encoding="utf-8") as stream:
        for case in selected[:args.limit]:
            try:
                for row in measure(case, args.batches, args.calls):
                    stream.write(json.dumps(row) + "\n")
                passed.append(case)
                print(case["case_id"], "passed", flush=True)
            except Exception as error:
                failed = True
                stream.write(json.dumps({"case_id": case["case_id"], "correctness": "failed",
                                         "error": repr(error)}) + "\n")
                print(case["case_id"], repr(error), flush=True)
                if args.limit:
                    break
    return int(not collect_dispatch(passed, args.output) or failed)


if __name__ == "__main__":
    raise SystemExit(main())
