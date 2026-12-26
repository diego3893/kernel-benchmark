"""One operator on a single visible MLU. Timing results never update legacy indices."""
import bisect
import json
import math
import os
import statistics
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

from active_pool import ROOT, save

SAMPLES = 32
EVENT = dict(warmup=50, batches=5, calls_per_batch=100, captured_calls=10)


def interval_union_us(intervals):
    if not intervals:
        raise ValueError("Missing device kernels")
    end = -math.inf
    total = 0.
    for start, stop in sorted(intervals):
        if not math.isfinite(start) or not math.isfinite(stop) or stop <= start:
            raise ValueError("Invalid kernel interval")
        total += max(0., stop-max(start, end))
        end = max(stop, end)
    return total


def extract(events):
    # CPU ranges enclose submission and queue synchronization. Chrome trace units are us.
    markers = [f"active_call_{i}" for i in range(SAMPLES)]
    windows = {}
    kernels = []
    for event in events:
        cat = event.get("cat")
        if event.get("ph") != "X" or cat not in {"kernel", "user_annotation"}:
            continue
        name = event["name"]
        start = float(event["ts"])
        duration = float(event["dur"])
        if cat == "kernel":
            kernels.append((start, duration, name))
        elif name in markers:
            if name in windows:
                raise ValueError("Duplicate call marker")
            windows[name] = (start, start+duration)
    if set(windows) != set(markers):
        raise ValueError("Incomplete profiler markers")
    bounds = [windows[name] for name in markers]
    starts = [a for a, _ in bounds]
    if any(a >= b or (i and bounds[i-1][1] > a) for i, (a,b) in enumerate(bounds)):
        raise ValueError("Overlapping or invalid call markers")
    groups = [[] for _ in markers]
    for start, duration, name in sorted(kernels):
        i = bisect.bisect_right(starts, start)-1
        if i < 0 or start+duration > bounds[i][1]:
            raise ValueError(f"Kernel outside synchronized calls: {name}")
        groups[i].append((start-starts[i], duration, name))
    times = [interval_union_us([(t,t+d) for t,d,_ in group]) for group in groups]
    ordered = sorted(times)
    return {"kernel_active_p50_us": statistics.median(times),
            "kernel_active_p95_us": ordered[math.ceil(.95*SAMPLES)-1],
            "kernel_active_mean_us": statistics.mean(times),
            "kernel_active_min_us": ordered[0], "kernel_active_max_us": ordered[-1],
            "kernel_active_samples_us": times, "kernel_counts": list(map(len, groups)),
            "kernels_by_call": groups}


def profile(call, path):
    import torch
    torch.mlu.synchronize()
    kinds = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[kinds.CPU, kinds.PrivateUse1]) as prof:
        for i in range(SAMPLES):
            with torch.profiler.record_function(f"active_call_{i}"):
                call()
                torch.mlu.synchronize()
    prof.export_chrome_trace(str(path))
    data = extract(json.loads(path.read_text(encoding="utf8"))["traceEvents"])
    path.unlink()
    return data


def suite(root, workspace):
    import migration
    import mixed_migration
    import sparse_migration
    import case_migration
    import case_native
    if root.name in json.loads((ROOT/"local_ports.json").read_text())["operators"]:
        case_migration.build(root, workspace)
        return None, None, {"cases": list(case_native.cases(root).values())}
    module = (sparse_migration if root.name in sparse_migration.OPS else
              mixed_migration if root.name in mixed_migration.OPS else migration)
    config = module.config_for(root)
    library, _ = module.build(root, workspace)
    return module, library, config


def outputs(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


@contextmanager
def bindings(root, module, library, config, case):
    import torch
    import case_migration
    import case_native
    import migration
    import sparse_migration
    if module is None:
        key = case["case_id"]
        expected = outputs(case_migration.prepare(root.name, key, "reference")())
        try:
            yield expected, lambda solution: case_migration.prepare(root.name, key, solution)
        finally:
            torch.mlu.synchronize()
            case_native.release()
        return
    if module is migration:
        x = module.make_input(case)
        expected = [module.reference_for(root)(x)]
        device = x.to("mlu")
        native = module.Native(library, case)
    else:
        role = int(config["role"])
        cpu = module.inputs_for(root, case)
        placeholders = [torch.zeros(shape, dtype=torch.float32) for shape in case["output_shapes"]]
        ref = module.reference(root)
        if module is sparse_migration:
            cpu, counts = cpu
            expected = [ref(*cpu, counts, placeholders[0])]
        else:
            expected = outputs(ref(*cpu, *placeholders))
        device = [x.to("mlu") for x in cpu]
        native = module.Native(library, case, role)

    def bind(solution):
        selector = int(solution == "custom")
        buffers = [torch.empty_like(x, device="mlu") for x in expected]
        target = buffers if module not in (migration, sparse_migration) else buffers[0]

        def invoke():
            native.launch(selector, device, target)
            return buffers
        return invoke

    try:
        yield expected, bind
    finally:
        torch.mlu.synchronize()
        native.close()


def compare(op, case, config, got, expected):
    import torch
    actual = [x.detach().cpu() for x in outputs(got)]
    if len(actual) != len(expected):
        raise ValueError("Wrong number of outputs")
    # Detection operators only define the prefix indicated by their count.
    prefix = {}
    if op in {"nms", "nms_rotated", "poly_nms", "generate_proposals_v2", "voxelization"}:
        count = int(expected[-1].item())
        prefix = {i: count for i in range({"generate_proposals_v2": 2, "voxelization": 3}.get(op, 1))}
    errors = []
    for i, (x,y) in enumerate(zip(actual, expected)):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"Output {i}: {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}")
        if i in prefix:
            x, y = x[:prefix[i]], y[:prefix[i]]
        tol = .003 if x.dtype in (torch.float16, torch.bfloat16) else 1e-4
        protocol = config.get("protocol", {})
        atol, rtol = protocol.get("atol", tol), protocol.get("rtol", tol)
        if op in {"abs","sqrt"} and case["dtype"] == "fp32":
            atol = rtol = 1e-5
        if not (x.is_floating_point() or x.is_complex()):
            atol = rtol = 0
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError(f"Nonfinite output {i}")
        torch.testing.assert_close(x, y, atol=atol, rtol=rtol)
        delta = (x-y).abs().double()
        errors.append(dict(atol=atol, rtol=rtol, max_abs=delta.max().item() if x.numel() else 0,
                           max_rel=(delta/y.abs().double().clamp_min(1e-30)).max().item() if x.numel() else 0))
    return errors


def evaluate(root, card, folder):
    import migration
    workspace = Path(os.environ["BENCH_WORKSPACE"])
    module, library, config = suite(root, workspace)
    save(folder/"build.json", json.loads((workspace/"build/migration"/root.name/"build.json").read_text()))
    # Reject a card claimed by another user during compilation.
    migration.wait_idle(card, folder/"idle.log")
    import torch
    import torch_mlu
    if torch.mlu.device_count() != 1:
        raise ValueError("Expected one visible MLU")
    monitor = migration.DeviceMonitor(card, folder/"monitor.jsonl")
    monitor.start()
    failures = []
    passed = 0
    solution = None
    try:
        save(folder/"environment.json", dict(card=card, model=torch.mlu.get_device_name(),
             torch=torch.__version__, torch_mlu=torch_mlu.__version__, pid=os.getpid()))
        with (folder/"labels.jsonl").open("w", encoding="utf8") as stream:
            for case in config["cases"]:
                key = case["case_id"]
                monitor.check()
                solution = "reference"
                try:
                    with bindings(root, module, library, config, case) as (expected, bind):
                        for solution in ("official", "custom"):
                            try:
                                call = bind(solution)
                                got = call()
                                torch.mlu.synchronize()
                                errors = compare(root.name, case, config, got, expected)
                                batches = migration.measure(call, EVENT)
                                timing = profile(call, folder/"current.chrome.json")
                                monitor.check()
                                row = dict(operator=root.name, case_id=key, solution=solution,
                                           timing_method="kernel_active_p50_us", dtype=case.get("dtype"),
                                           input_shapes=case["input_shapes"], output_shapes=case["output_shapes"],
                                           physical_card=card, correctness="passed", errors=errors,
                                           event_batch_means_us=batches, event_p50_us=statistics.median(batches),
                                           device_latency_us=timing["kernel_active_p50_us"], **timing)
                                stream.write(json.dumps(row, allow_nan=False)+"\n")
                                stream.flush()
                                passed += 1
                                print("PASS", key, solution, row["device_latency_us"])
                            except Exception as exc:
                                traceback.print_exc()
                                failures.append([key, solution, str(exc)[:1500]])
                                monitor.check()
                except Exception as exc:
                    traceback.print_exc()
                    failures.append([key, solution, str(exc)[:1500]])
                    monitor.check()
    finally:
        monitor.stop()
    monitor.check()
    expected_count = len(config["cases"])*2
    ok = not failures and passed == expected_count and passed > 0
    save(folder/"status.json", dict(status="passed" if ok else "failed", card=card,
                                    labels=passed, expected=expected_count, failures=failures))
    return int(not ok)


if __name__ == "__main__":
    op, device_id, directory = sys.argv[1:]
    folder = Path(directory)
    try:
        sys.exit(evaluate(ROOT/op, int(device_id), folder))
    except Exception as exc:
        save(folder/"status.json", dict(status="failed", card=int(device_id), error=str(exc)))
        raise
