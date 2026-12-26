#!/usr/bin/env python3
"""Plan and run the configured device benchmarks using the original runners."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CUDA = ROOT / "CUDA" / "A100_80GB"
MLU = ROOT / "Cambricon" / "MLU580-X4"
MLUOPS = MLU / "MLU-ops-v1.8.1"
PLATFORMS = {
    "a100-80gb": CUDA, "a100-40gb": ROOT / "CUDA" / "A100_40GB", "mlu580-x4": MLU,
}
FLAGGEMS_PINS = {
    "mm": "2f40eaf6f323327cf53b94f30f3a6c343149dcfa",
    "bmm": "b684fbc78add740db16dd414cad75dd2d2105ae3",
}


@dataclass(frozen=True)
class Job:
    backend: str
    path: Path

    @property
    def name(self):
        return self.path.name

    @property
    def key(self):
        return f"{self.backend}/{self.name}"

    def cases(self):
        rows = read_json(self.path / "cases.json")
        if (not rows or len({row["case_id"] for row in rows}) != len(rows)
                or any(row.get("operation", row.get("operator")) != self.name for row in rows)):
            raise ValueError(f"Invalid manifest: {self.path / 'cases.json'}")
        return rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def has_kernel_trace(row):
    if row.get("kernel_trace_source") not in {"gtest_cnpapi", "separate_dispatch_log", "cnperf_activity"}:
        return False
    try:
        trace = json.loads(row.get("kernel_trace", ""))
    except (ValueError, TypeError):
        return False
    if isinstance(trace, dict):
        return bool(trace) and all(isinstance(name, str) and name.strip() and
                                  isinstance(count, (int, float)) and not isinstance(count, bool)
                                  and math.isfinite(count) and count > 0
                                  for name, count in trace.items())
    if isinstance(trace, list):
        return bool(trace) and all(isinstance(entry, dict) and isinstance(entry.get("kernel"), str)
                                  and entry["kernel"].strip() for entry in trace)
    return False


def jobs_for(platform):
    base = PLATFORMS[platform]
    if platform == "mlu580-x4":
        operators = [Job("mluops", path.parent) for path in sorted(MLUOPS.glob("*/cases.json"))]
        return operators + [Job("flaggems", base / "FlagGems" / op) for op in FLAGGEMS_PINS]
    operators = [Job("cutlass", base / "CUTLASS" / op) for op in ("gemm", "batched_gemm")]
    if platform == "a100-80gb":
        operators.extend(Job("flaggems", base / "FlagGems" / op) for op in FLAGGEMS_PINS)
    return [job for job in operators if (job.path / "cases.json").is_file()]


def complete(job, cases):
    results = job.path / "results"
    indexes = [results / "official.json", *sorted(results.glob("*/index.json"))]
    for index in indexes:
        if not index.is_file():
            continue
        archived = read_json(index)
        labels_path = index.parent / archived["labels"]
        observations = index.parent / archived["observations"]
        manifest = index.parent / archived["manifest"] if "manifest" in archived else labels_path.with_name("cases.json")
        if (not manifest.is_file() or not labels_path.is_file() or not observations.is_file()
                or read_json(manifest) != cases):
            continue
        with labels_path.open(encoding="utf-8", newline="") as stream:
            labels = list(csv.DictReader(stream))
        if job.backend == "mluops" and not all(has_kernel_trace(row) for row in labels):
            continue
        cards = archived.get("physical_cards", [archived.get("physical_card", archived.get("physical_gpu"))])
        expected = {(case["case_id"], str(card)) for case in cases for card in cards}
        actual = {(row["case_id"], row.get("physical_gpu", row.get("physical_card")))
                  for row in labels if row["correctness"] == "passed"}
        if actual == expected and len(labels) == len(expected) == archived["valid_labels"]:
            return True
    return False


def command(*args, env):
    subprocess.run([str(arg) for arg in args], check=True, env=env)


def validate_records(job, output, cases, devices, batches, observations, *,
                     labels_name="labels.csv", require_trace=True):
    with (output / labels_name).open(encoding="utf-8", newline="") as stream:
        labels = list(csv.DictReader(stream))
    if not labels:
        raise ValueError(f"No valid labels in {output}")
    device_field = "physical_gpu" if "latency_us" in labels[0] else "physical_card"
    expected = {(case["case_id"], str(device)) for case in cases for device in devices}
    actual = {(row["case_id"], row[device_field]) for row in labels if row["correctness"] == "passed"}
    if actual != expected or len(labels) != len(expected):
        raise ValueError(f"Incomplete labels in {output}")
    if job.backend == "mluops" and require_trace:
        missing = [row["case_id"] for row in labels if not has_kernel_trace(row)]
        if missing:
            raise ValueError(f"Missing actual kernel traces for {len(missing)} labels in {output}. "
                             "Preserve timings and collect separate traces before publishing an index.")
    with (output / observations).open(encoding="utf-8", newline="") as stream:
        rows = ([json.loads(line) for line in stream] if observations.endswith(".jsonl")
                else list(csv.DictReader(stream)))
    expected_batches = {(*key, batch) for key in expected for batch in range(1, batches + 1)}
    recorded = {(row["case_id"], str(row.get(device_field, devices[0])), int(row["batch"]))
                for row in rows if row.get("status", row.get("correctness")) == "passed"}
    count = len(rows)
    if recorded != expected_batches or count != len(expected_batches):
        raise ValueError(f"Incomplete observations in {output}")
    return labels, count


def record_index(job, output, cases, devices, batches, observations, *, labels_name="labels.csv"):
    labels, count = validate_records(job, output, cases, devices, batches, observations,
                                     labels_name=labels_name)
    index = {
        "run_id": output.name, "operation": job.name, "cases": len(cases), "physical_cards": devices,
        "valid_labels": len(labels), "batch_records": count, "batch_records_per_label": batches,
        "manifest": "cases.json", "labels": labels_name, "observations": observations,
    }
    summary_name = "summary.with-traces.json" if labels_name == "labels.with-traces.csv" else "summary.json"
    summary = output / summary_name
    if not summary.is_file():
        data = {"cases": len(cases), "valid_labels": len(labels), "observations": count}
        summary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    index["summary"] = summary_name
    if job.backend == "mluops":
        index.update(protocol_complete=True, protocol_status="complete", labels_with_kernel_trace=len(labels))
        sources = {row["kernel_trace_source"] for row in labels}
        if len(sources) == 1:
            index["trace_collector"] = sources.pop()
    save_index(output / "index.json", index)
    official = output.parent / "official.json"
    official_index = dict(index)
    for key in ("manifest", "labels", "observations", "summary"):
        if key in index:
            official_index[key] = f"{output.name}/{index[key]}"
    same_run = official.is_file() and read_json(official).get("run_id") == output.name
    save_index(official, official_index, exclusive=not same_run, staging=output / ".official.json")


def save_index(path, index, *, exclusive=False, staging=None):
    staged = staging or path.with_suffix(".tmp")
    staged.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    if not exclusive:
        staged.replace(path)
        return
    try:
        if os.name == "nt":
            staged.rename(path)
        else:
            os.link(staged, path)
    except FileExistsError:
        pass
    finally:
        staged.unlink(missing_ok=True)


def mlu_trace_command(request, env):
    env_file = env.get("BENCH_ENV", str(Path(env["BENCH_WORKSPACE"]) / "env.sh"))
    # Pass paths as positional arguments, including workspaces containing spaces.
    command("bash", "-c", 'set -e; if [ -f "$1" ]; then source "$1"; fi; shift; '
            'command -v cnperf-cli >/dev/null; exec "$@"', "benchmark-trace", env_file, *request, env=env)


def trace_mlu_run(output, devices, env, *, probe=False):
    request = ["python3", MLUOPS / "backfill_kernel_traces.py", "--workspace", env["BENCH_WORKSPACE"],
               "--devices", *devices, "--run-dir", output]
    if probe:
        request.append("--probe")
    mlu_trace_command(request, env)


def run_job(job, platform, run_id, devices, cases, env):
    output = job.path / "results" / run_id
    labels_name = "labels.csv"
    if platform.startswith("a100"):
        batches = 10 if platform == "a100-40gb" else 5
        env = dict(env, DEVICE_INDEX=str(devices[0]), BENCH_BATCHES=str(batches))
        command("bash", CUDA / "run.sh", run_id, job.backend, job.name, env=env)
        command("python3", CUDA / "summarize.py", output, "--batches", batches, env=env)
    elif job.backend == "mluops":
        batches = 5
        env = dict(env, OPERATOR=job.name, RUN_ID=run_id, REQUIRE_IDLE="1", BATCHES="5", REPEAT="100",
                   WARMUP_REPEAT="50", TRACE_KERNELS="0",
                   DEVICES=" ".join(map(str, devices)))
        mlu_trace_command(["true"], env)  # Fail before timing if CNPerf is unavailable.
        command("bash", MLUOPS / "run.sh", env=env)
        validate_records(job, output, cases, devices, batches, "observations.csv", require_trace=False)
        trace_mlu_run(output, devices, env)
        labels_name = "labels.with-traces.csv"
    else:
        batches = 5
        env["BENCH_ENV"] = env.get("BENCH_FLAGGEMS_ENV", str(Path(env["BENCH_WORKSPACE"]) / "env-flaggems.sh"))
        env["BENCH_FLAGGEMS_COMMIT"] = FLAGGEMS_PINS[job.name]
        if job.name == "bmm":
            env["BENCH_FLAGGEMS"] = env.get("BENCH_FLAGGEMS_BMM", str(Path(env["BENCH_WORKSPACE"]) / "FlagGems-legacy-bmm"))
        command("bash", MLU / "FlagGems" / "run.sh", run_id, job.name, devices[0], env=env)
        command("python3", MLU / "FlagGems" / "summarize.py", output, env=env)
    observations = ("observations.jsonl" if platform == "mlu580-x4" and job.backend == "flaggems"
                    else "observations.csv")
    record_index(job, output, cases, devices, batches, observations, labels_name=labels_name)


def run_pending(pending, args, env):
    def attempt(entry, devices):
        job, cases = entry
        cards = ",".join(map(str, devices))
        print(f"START {args.platform} {job.key} cards={cards}", flush=True)
        try:
            if getattr(args, "format", "legacy") == "flashinfer":
                command("bash", MLUOPS / "run_migration.sh", job.name, devices[0], args.run_id, env=env.copy())
            else:
                run_job(job, args.platform, args.run_id, devices, cases, env.copy())
        except (subprocess.CalledProcessError, OSError, ValueError) as error:
            print(f"FAILED {job.key} cards={cards}: {error}", file=sys.stderr, flush=True)
            return job.key
        print(f"DONE {job.key} cards={cards}", flush=True)
        return None

    if args.platform != "mlu580-x4" or args.replicate_mlu or len(args.devices) == 1:
        outcomes = [attempt(entry, args.devices if entry[0].backend == "mluops" else args.devices[:1])
                    for entry in pending]
        return sorted(outcome for outcome in outcomes if outcome)

    env = dict(env, BENCH_MLU_POOL=" ".join(map(str, args.devices)))
    remaining = iter(pending)
    failed = []
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        active = {pool.submit(attempt, entry, [card]): card for card, entry in zip(args.devices, remaining)}
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                card = active.pop(future)
                outcome = future.result()
                if outcome:
                    failed.append(outcome)
                entry = next(remaining, None)
                if entry is not None:
                    active[pool.submit(attempt, entry, [card])] = card
    return sorted(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=PLATFORMS, required=True)
    parser.add_argument("--format", choices=("legacy", "flashinfer", "active"), default="legacy",
                        help="active: auto-select idle MLU cards and profile all migrated official/custom kernels")
    parser.add_argument("--idle-timeout", type=int, default=1800, help="Active mode: seconds to wait without a free card")
    parser.add_argument("--resume", action="store_true", help="Active mode: retry unfinished operators in --run-id")
    parser.add_argument("--devices", type=int, nargs="+", help="Physical card IDs; MLU jobs share these cards")
    parser.add_argument("--replicate-mlu", action="store_true",
                        help="Run every MLU-OPS operator on each specified card sequentially")
    parser.add_argument("--operator", action="append", help="Backend and operator, e.g. mluops/abs; repeatable")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("batch-%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("BENCH_WORKSPACE", ROOT.parent)))
    parser.add_argument("--build", action="store_true", help="Build CUTLASS and/or MLU-OPS before timing")
    parser.add_argument("--all", action="store_true", help="Also rerun jobs with complete data")
    parser.add_argument("--dry-run", action="store_true", help="Show the job plan without using devices or writing files")
    parser.add_argument("--trace-only", action="store_true", help="Backfill MLU kernel evidence while preserving timing batches")
    parser.add_argument("--trace-probe", action="store_true", help="With --trace-only, validate one case before full collection")
    parser.add_argument("--trace-run", type=Path,
                        help="With --trace-only, finish traces for one existing MLU-OPS run directory without retiming")
    args = parser.parse_args()
    if args.resume and args.format != "active":
        parser.error("--resume requires --format active")
    if args.format == "flashinfer" and (args.platform != "mlu580-x4" or args.trace_only or args.replicate_mlu):
        parser.error("--format flashinfer requires MLU580-X4; trace recovery/replication use the legacy entry")
    if args.trace_probe and not args.trace_only:
        parser.error("--trace-probe requires --trace-only")
    if args.trace_run and not args.trace_only:
        parser.error("--trace-run requires --trace-only")
    if args.devices and (len(set(args.devices)) != len(args.devices) or any(card < 0 for card in args.devices)):
        parser.error("Supply distinct, nonnegative physical card IDs")
    if args.platform == "mlu580-x4" and args.devices and any(card > 7 for card in args.devices):
        parser.error("MLU580-X4 physical card IDs must be within 0–7")
    if args.format == "active":
        if args.platform != "mlu580-x4" or args.trace_only or args.replicate_mlu:
            parser.error("active requires MLU580-X4 without replication or trace-only")
        if args.idle_timeout < 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
            parser.error("Invalid idle timeout or run ID")
        sys.path.insert(0, str(MLUOPS))
        from active_pool import schedule
        return schedule(args)
    if args.trace_only:
        if args.platform != "mlu580-x4" or not args.devices:
            parser.error("--trace-only requires --platform mlu580-x4 and --devices")
        if args.dry_run or args.build or args.all or args.replicate_mlu:
            parser.error("--trace-only collects evidence from the existing archived runs")
        env = dict(os.environ, BENCH_WORKSPACE=str(args.workspace.resolve()))
        if args.trace_run:
            output = args.trace_run.resolve()
            matches = [job for job in jobs_for(args.platform)
                       if job.backend == "mluops" and output.parent == (job.path / "results").resolve()]
            if len(matches) != 1:
                parser.error("--trace-run must name a configured MLU-OPS operator's results/<run-id> directory")
            job = matches[0]
            if args.operator and set(args.operator) != {job.key}:
                parser.error("--operator must match --trace-run")
            cases = read_json(output / "cases.json")
            protocol = dict(line.split("=", 1) for line in (output / "protocol.txt").read_text().splitlines())
            devices = list(map(int, protocol["devices"].split()))
            batches = int(protocol["batches"])
            if not set(devices).issubset(args.devices):
                parser.error("--devices must include all original physical cards for --trace-run")
            validate_records(job, output, cases, devices, batches, "observations.csv", require_trace=False)
            trace_mlu_run(output, devices, env, probe=args.trace_probe)
            if not args.trace_probe:
                record_index(job, output, cases, devices, batches, "observations.csv",
                             labels_name="labels.with-traces.csv")
            return 0
        request = ["python3", MLUOPS / "backfill_kernel_traces.py",
                   "--workspace", args.workspace.resolve(), "--devices", *args.devices]
        for selected in args.operator or []:
            if not selected.startswith("mluops/"):
                parser.error("--trace-only operator selection must use mluops/<name>")
            request.extend(["--operator", selected.split("/", 1)[1]])
        if args.trace_probe:
            request.append("--probe")
        mlu_trace_command(request, env)
        return 0
    if args.replicate_mlu and args.platform != "mlu580-x4":
        parser.error("--replicate-mlu requires --platform mlu580-x4")
    jobs = jobs_for(args.platform)
    if args.format == "flashinfer":
        jobs = [job for job in jobs if job.backend == "mluops"
                and (job.path / "test.py").is_file() and (job.path / "cases.yaml").is_file()]
    if args.operator and (missing := set(args.operator) - {job.key for job in jobs}):
        parser.error(f"Unconfigured operators for {args.platform}: {', '.join(sorted(missing))}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error("Use letters, digits, underscores or hyphens in --run-id")

    pending = []
    for job in jobs:
        if args.operator and job.key not in args.operator:
            continue
        cases = job.cases()
        if args.format == "flashinfer":
            selected = job.path / "migration.json"
            accepted = False
            if selected.is_file():
                migration = read_json(selected)
                acceptance_path = job.path / migration["index"]
                config_path = acceptance_path.parent / "cases.yaml"
                accepted = (migration.get("status") == "accepted" and acceptance_path.is_file()
                            and read_json(acceptance_path).get("status") == "PASSED" and config_path.is_file()
                            and config_path.read_text(encoding="utf-8") == (job.path / "cases.yaml").read_text(encoding="utf-8"))
                if accepted and job.name in {"abs", "sqrt"}:
                    files = [job.path / "mlu_/kernel.mlu", job.path / "mlu_/adapter.py",
                             job.path / "official_/kernel.cpp", job.path / "official_/adapter.py",
                             MLUOPS / "unary_runtime.py", MLUOPS / "unary_custom_runtime.py",
                             MLUOPS / "unary_official_runtime.py", MLUOPS / "unary_official.h", MLUOPS / "migration.py"]
                    current_sources = {p.relative_to(MLUOPS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in files}
                    accepted = migration.get("implementation_sha256") == current_sources
                if accepted and job.name.startswith("indice_convolution_"):
                    files = [job.path / "mlu_/kernel.mlu", job.path / "mlu_/adapter.py",
                             job.path / "official_/kernel.cpp", job.path / "official_/adapter.py"]
                    files += [MLUOPS / name for name in ("sparse_custom.h", "sparse_official.h", "sparse_common.py",
                              "sparse_custom_runtime.py", "sparse_official_runtime.py", "sparse_migration.py")]
                    current_sources = {p.relative_to(MLUOPS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in files}
                    accepted = migration.get("implementation_sha256") == current_sources
                if accepted and job.name in {"dcn_forward", "dcn_backward_data", "dcn_backward_weight",
                                             "ms_deform_attn_forward", "ms_deform_attn_backward"}:
                    files = [job.path / "mlu_/kernel.mlu", job.path / "mlu_/adapter.py",
                             job.path / "official_/kernel.cpp", job.path / "official_/adapter.py"]
                    files += [MLUOPS / name for name in ("dcn_custom.h", "dcn_official.h", "msda_custom.h",
                              "msda_official.h", "mixed_common.py", "mixed_custom_runtime.py",
                              "mixed_official_runtime.py", "mixed_migration.py")]
                    current_sources = {p.relative_to(MLUOPS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in files}
                    accepted = migration.get("implementation_sha256") == current_sources
            planned = args.all or not accepted
        else:
            planned = args.all or not complete(job, cases)
        print(f"{'RUN' if planned else 'SKIP'} {args.platform} {job.key} ({len(cases)} cases)", flush=True)
        if planned:
            pending.append((job, cases))
    if args.dry_run:
        return 0
    if not pending:
        print("No remaining configured operators. Add a case manifest or use --all to rerun.")
        return 0
    if not args.devices or (args.platform.startswith("a100") and len(args.devices) != 1):
        parser.error("Supply --devices (exactly one physical card for A100)")
    for job, _ in pending:
        if (job.path / "results" / args.run_id).exists():
            parser.error(f"Run already exists for {job.key}. Choose a new --run-id.")
    env = dict(os.environ, BENCH_WORKSPACE=str(args.workspace.resolve()))
    if args.platform.startswith("a100"):
        env["BENCH_CUDA_ROOT"] = str(PLATFORMS[args.platform])
        if args.platform == "a100-40gb":
            env.setdefault("CUTLASS_BUILD", str(args.workspace.resolve() / "build" / "cutlass-sm80-40gb"))
    if args.build:
        if any(job.backend == "cutlass" for job, _ in pending):
            command("bash", CUDA / "build_cutlass.sh", env=env)
        if any(job.backend == "mluops" for job, _ in pending):
            compiled = ";".join(job.name for job in jobs if job.backend == "mluops")
            command("bash", MLUOPS / "build_upstream.sh", env=dict(env, MLUOPS_OPERATORS=compiled))
    failed = run_pending(pending, args, env)
    if failed:
        print(f"Failed operators: {', '.join(failed)}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
