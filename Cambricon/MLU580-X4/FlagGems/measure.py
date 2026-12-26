#!/usr/bin/env python3
"""Measure and trace the Cambricon implementations of FlagGems mm and bmm."""

import argparse
import importlib
import json
import time
from pathlib import Path

import flag_gems
import torch
import torch_mlu
import triton


def make_inputs(case):
    m, n, k, batch = (case[key] for key in ("m", "n", "k", "batch_count"))
    prefix = (batch,) if case["operation"] == "bmm" else ()
    dtype = {"f16": torch.float16, "bf16": torch.bfloat16}[case["dtype"]]
    gen = torch.Generator().manual_seed(23)
    a = torch.empty((*prefix, m, k)).uniform_(-1, 1, generator=gen).to(device="mlu", dtype=dtype)
    b = torch.empty((*prefix, n, k)).uniform_(-1, 1, generator=gen).to(device="mlu", dtype=dtype)
    return a, b.transpose(-1, -2)


def selected_config(name):
    module = importlib.import_module(f"_cambricon.ops.{name}")
    kernel = getattr(module, name + "_kernel")
    while kernel is not None:
        best = getattr(kernel, "best_config", None)
        if best is not None:
            return dict(best.all_kwargs())
        kernel = getattr(kernel, "fn", None)
    return None


def measure(case, args):
    a, b = make_inputs(case)
    name = case["operation"]
    op = getattr(torch, name)
    reference = op(a, b)
    torch.mlu.synchronize()
    with flag_gems.use_gems(include=[name]):
        actual = op(a, b)
        rtol, atol = {"f16": (0.02, 0.03), "bf16": (0.04, 0.12)}[case["dtype"]]
        torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
        max_error = (actual.cpu().float() - reference.cpu().float()).abs().max().item()
        config = selected_config(name)
        for _ in range(args.warmup):
            op(a, b)
        torch.mlu.synchronize()

        graph = None
        graph_error = None
        if not args.eager and args.calls % 10 == 0:
            try:
                graph = torch.mlu.MLUGraph()
                with torch.mlu.graph(graph):
                    for _ in range(10):
                        captured = op(a, b)
                graph.replay()
                torch.mlu.synchronize()
                torch.testing.assert_close(captured, reference, rtol=rtol, atol=atol)
            except (RuntimeError, AttributeError) as err:
                graph_error = str(err)
                graph = None
                print(case["case_id"], "graph unavailable", graph_error, flush=True)
        for batch in range(1, args.batches + 1):
            start = torch.mlu.Event(enable_timing=True)
            end = torch.mlu.Event(enable_timing=True)
            begin = time.time()
            start.record()
            if graph is None:
                for _ in range(args.calls):
                    op(a, b)
            else:
                for _ in range(args.calls // 10):
                    graph.replay()
            end.record()
            end.synchronize()
            yield {"case_id": case["case_id"], "batch": batch, "begin": begin, "end": time.time(),
                   "mean_us": start.elapsed_time(end) * 1000 / args.calls, "calls": args.calls,
                   "timing_method": "mlu_graph_events" if graph is not None else "mlu_stream_events",
                   "graph_error": graph_error, "max_abs_error": max_error, "correctness": "passed",
                   "input_strides": [list(a.stride()), list(b.stride())], "output_strides": list(actual.stride()),
                   "tuned_config": config, "rtol": rtol, "atol": atol}


def trace_dispatch(cases, output):
    device_activity = torch.profiler.ProfilerActivity.PrivateUse1
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, device_activity]) as prof:
        for case in cases:
            a, b = make_inputs(case)
            torch.mlu.synchronize()
            with flag_gems.use_gems(include=[case["operation"]]):
                with torch.profiler.record_function("bench_case:" + case["case_id"]):
                    getattr(torch, case["operation"])(a, b)
                    torch.mlu.synchronize()
    prof.export_chrome_trace(str(output / "dispatch.chrome.json"))
    events = prof.events()
    device_events = [(e.time_range.start, e.name) for e in events
                     if e.device_type == torch.autograd.DeviceType.PrivateUse1 and not e.name.startswith("bench_case:")]
    dispatch = {}
    for event in events:
        if event.name.startswith("bench_case:") and event.device_type == torch.autograd.DeviceType.CPU:
            dispatch[event.name[len("bench_case:"):]] = list(dict.fromkeys(
                name for start, name in device_events if event.time_range.start <= start <= event.time_range.end))
    (output / "dispatch.json").write_text(json.dumps(dispatch, indent=2) + "\n", encoding="utf-8")
    print("traced cases", sum(bool(names) for names in dispatch.values()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    assert torch.mlu.device_count() == 1 and "580" in torch.mlu.get_device_name()
    assert flag_gems.vendor_name == "cambricon"
    selected = json.loads(args.cases.read_text(encoding="utf-8"))[:args.limit]
    metadata = {"device": torch.mlu.get_device_name(), "torch": torch.__version__,
                "torch_mlu": getattr(torch_mlu, "__version__", None), "triton": triton.__version__,
                "flag_gems": flag_gems.__file__, "visible_devices": torch.mlu.device_count(),
                "calls": args.calls, "batches": args.batches, "warmup": args.warmup}
    (args.output / "runtime.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    passed = []
    with (args.output / "observations.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
        for case in selected:
            print(case["case_id"], "start", flush=True)
            try:
                for row in measure(case, args):
                    stream.write(json.dumps(row, default=str) + "\n")
                passed.append(case)
                print(case["case_id"], "passed", flush=True)
            except Exception as err:
                stream.write(json.dumps({"case_id": case["case_id"], "correctness": "failed",
                                         "error": repr(err)}) + "\n")
                print(case["case_id"], repr(err), flush=True)
    try:
        if passed:
            trace_dispatch(passed, args.output)
    except Exception as err:
        (args.output / "dispatch-error.txt").write_text(repr(err) + "\n", encoding="utf-8")
    return int(len(passed) != len(selected))


if __name__ == "__main__":
    raise SystemExit(main())
