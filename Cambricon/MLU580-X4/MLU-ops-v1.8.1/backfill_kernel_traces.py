#!/usr/bin/env python3
"""Collect CNPerf 6.7 kernel evidence without replacing existing timing batches."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from summarize import read_xml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
from benchmark import has_kernel_trace


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def write_json(path, data):
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_bytes((json.dumps(data, indent=2) + "\n").encode())
    staged.replace(path)


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@contextmanager
def lock(path):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def run(command, destination, env, cwd):
    with destination.open("w", encoding="utf-8") as stream:
        subprocess.run(list(map(str, command)), env=env, cwd=cwd, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def kernel_names(document):
    """Accept device kernel events, excluding host API events and metadata."""
    events = document.get("traceEvents", []) if isinstance(document, dict) else document
    if not isinstance(events, list):
        return Counter()
    counts = Counter()
    for event in events:
        if not isinstance(event, dict) or event.get("ph") not in {"X", "B"}:
            continue
        category = str(event.get("cat", "")).lower()
        args = event.get("args") or {}
        if not isinstance(args, dict):
            continue
        explicit = next((args[key] for key in ("kernel_name", "Kernel Name", "kernelName")
                         if isinstance(args.get(key), str) and args[key].strip()), None)
        if not explicit and "kernel" not in category:
            continue
        if any(host in category for host in ("cnrt", "cndrv", "runtime", "host")):
            continue
        name = explicit or event.get("name", "")
        unresolved = str(name).strip().lower() in {"unknown", "<unknown>", "n/a", "null", "launch", "kernel_activity"}
        if isinstance(name, str) and name.strip() and not unresolved and not name.startswith(("cnrt", "cnInvoke", "cnGet", "0x")):
            counts[name.strip()] += 1
    return counts


def extract_names(directory):
    counts = Counter()
    schema = []
    for path in sorted(directory.rglob("*.json")):
        data = read_json(path)
        events = data.get("traceEvents", []) if isinstance(data, dict) else data
        if isinstance(events, list):
            schema.extend({"name": e.get("name"), "cat": e.get("cat"), "ph": e.get("ph"),
                           "args_keys": sorted((e.get("args") or {}).keys())}
                          for e in events[:20] if isinstance(e, dict) and isinstance(e.get("args") or {}, dict))
        counts.update(kernel_names(data))
    write_json(directory.parent / "timechart-schema.json", schema[:80])
    if not counts:
        raise ValueError(f"No device kernel events recognized. Inspect {directory.parent / 'timechart-schema.json'}")
    return dict(sorted(counts.items()))


def classify_kernels(counts):
    harness, operator = {}, {}
    for name, count in counts.items():
        # v1.8.1 calls this GTest helper before the operator's compute phase.
        target = harness if re.search(r"(?:^|\s)MLUBlockKernelFillRam\s*\(", name) else operator
        target[name] = count
    if not operator:
        raise ValueError("The trace contains only GTest helper kernels and cannot identify the operator")
    return operator, harness


def wait_idle(card, destination):
    for _ in range(12):
        text = subprocess.check_output(["cnmon"], text=True)
        destination.write_text(text, encoding="utf-8")
        lines = text.splitlines()
        idle = False
        for number, line in enumerate(lines[:-1]):
            if re.search(rf"^\|\s*{card}\s+", line) and "MLU580-X4" in line:
                idle = bool(re.search(r"\|\s*0%\s", line) and
                            re.search(r"\|\s*0\s+MiB\s*/", lines[number + 1]))
        processes = text.split("Processes:", 1)[-1] if "Processes:" in text else ""
        foreign = bool(re.search(rf"^\|\s*{card}\s+\S+\s+\d+\s", processes, re.M))
        if idle and not foreign:
            return
        time.sleep(2)
    raise ValueError(f"Physical card {card} did not become idle")


def prepare_task(operator, entry, dataset_path, workspace):
    labels_path = (dataset_path.parent / entry["labels"]).resolve()
    run_dir = labels_path.parent
    cases = read_json((dataset_path.parent / entry["manifest"]).resolve())
    cases = [dict(case, case_sha256=case.get("case_sha256") or
                  digest(run_dir / "cases" / case["case_path"])) for case in cases]
    protocol = dict(line.split("=", 1) for line in (run_dir / "protocol.txt").read_text().splitlines())
    build = Path(os.environ.get("MLUOPS_BUILD", workspace / ".checks/mlu-ops-v1.8.1-configure"))
    runner, library = build / "test/mluop_gtest", build / "lib/libmluops.so.1"
    fingerprints = {}
    environment = (run_dir / "environment.txt").read_text()
    for name, path in (("mluop_gtest", runner), ("libmluops.so.1", library)):
        match = re.search(rf"^([0-9a-f]{{64}})\s+{re.escape(name)}\s*$", environment, re.M)
        if not match or digest(path) != match[1]:
            raise ValueError(f"Recorded build fingerprint differs: {path}. Use the original build.")
        fingerprints[name] = match[1]
    timing_paths = [labels_path, (dataset_path.parent / entry["observations"]).resolve()]
    timing_sha256 = {str(path): digest(path) for path in timing_paths}
    return {"operator": operator, "run": run_dir, "labels_path": labels_path, "timing_sha256": timing_sha256,
            "cases": cases, "protocol": protocol, "runner": runner,
            "library": library, "fingerprints": fingerprints, "entry": entry}


def collect(task, case, card, workspace):
    run_dir = task["run"]
    snapshot = run_dir / "cases" / case["case_path"]
    if not case.get("case_sha256") or digest(snapshot) != case["case_sha256"]:
        raise ValueError(f"Case snapshot fingerprint mismatch: {snapshot}")
    base = run_dir / "kernel-backfill" / f"card-{card}" / case["case_id"]
    base.mkdir(parents=True, exist_ok=True)
    evidence = base / "evidence.json"
    expected = {"case_id": case["case_id"], "physical_card": card,
                "case_sha256": case["case_sha256"], "build_sha256": task["fingerprints"]}
    if evidence.exists():
        saved = read_json(evidence)
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Existing trace evidence differs: {evidence}")
        for name, checksum in saved["raw_files"].items():
            if digest(base / name) != checksum:
                raise ValueError(f"Trace artifact changed: {base / name}")
        all_kernels = saved.get("all_device_kernels", saved["kernels"])
        kernels, helpers = classify_kernels(all_kernels)
        if saved.get("classification") != "exclude_gtest_fill_ram_v1":
            saved.update(all_device_kernels=all_kernels, kernels=kernels, harness_kernels=helpers,
                         classification="exclude_gtest_fill_ram_v1")
            write_json(evidence, saved)
        if not has_kernel_trace({"kernel_trace_source": "cnperf_activity", "kernel_trace": json.dumps(saved["kernels"])}):
            raise ValueError(f"Empty saved kernel evidence: {evidence}")
        return saved

    attempt = base / ("attempt-" + str(time.time_ns()))
    attempt.mkdir()
    cases_dir = attempt / "cases"
    target = cases_dir / case["case_path"]
    target.parent.mkdir(parents=True)
    shutil.copyfile(snapshot, target)
    harness = attempt / ".gtest"
    config = Path("test/mlu_op_gtest/pb_gtest/gtest_config")
    source = Path(os.environ.get("MLUOPS_SOURCE", os.environ.get("ZCX_MLU_OPS_SOURCE", workspace / "mlu-ops-v1.8.1")))
    destination = harness / config
    destination.mkdir(parents=True)
    for name in ("test_list", "internal_test_list"):
        shutil.copyfile(source / config / name, destination / name)
    with (destination / "test_list").open("a") as stream:
        stream.write("\n" + task["operator"] + "\n")
    cwd = harness / "build/test"
    cwd.mkdir(parents=True)
    env = dict(os.environ, MLU_VISIBLE_DEVICES=str(card))
    env.pop("MLUOP_GTEST_ENABLE_CNPAPI", None)
    env["LD_LIBRARY_PATH"] = str(task["library"].parent) + ":" + env.get("LD_LIBRARY_PATH", "")
    wait_idle(card, attempt / "idle-before.log")
    report = attempt / "kernels.cnperf-rep"
    xml = attempt / "case.xml"
    command = ["cnperf-cli", "record", "--device_task=kernel", "--device_task_mode=detail",
               "-o", report, task["runner"], f"--cases_dir={cases_dir}",
               f"--gtest_filter={task['operator']}/*", "--perf_repeat=1", f"--gtest_output=xml:{xml}"]
    write_json(attempt / "command.json", list(map(str, command)))
    run(command, attempt / "record.log", env, cwd)
    tests = read_xml(xml)
    if set(tests) != {case["case_id"]} or not tests[case["case_id"]][0]:
        raise ValueError(f"The isolated case failed correctness or case selection: {xml}")
    exported = attempt / "timechart"
    exported.mkdir()
    run(["cnperf-cli", "timechart", "--name", "kernels.json", "-o", exported, report],
        attempt / "export.log", env, cwd)
    all_kernels = extract_names(exported)
    kernels, helpers = classify_kernels(all_kernels)
    version = attempt / "cnperf-version.txt"
    version.write_bytes(subprocess.check_output(["cnperf-cli", "--version"]))
    artifacts = [report, xml, version, attempt / "record.log", attempt / "export.log", *exported.rglob("*.json")]
    saved = dict(expected, kernels=kernels, all_device_kernels=all_kernels, harness_kernels=helpers,
                 classification="exclude_gtest_fill_ram_v1", collector="cnperf_activity",
                 raw_files={path.relative_to(base).as_posix(): digest(path) for path in artifacts})
    write_json(evidence, saved)
    print(f"TRACED {task['operator']}/{case['case_id']} card={card} kernels={len(kernels)}", flush=True)
    return saved


def merge(task, *, publish=True):
    if any(digest(Path(path)) != checksum for path, checksum in task["timing_sha256"].items()):
        raise ValueError(f"Archived timing data changed during collection for {task['operator']}")
    rows = table(task["labels_path"])
    original = [{key: value for key, value in row.items() if key not in {"kernel_trace", "kernel_trace_source"}} for row in rows]
    for row in rows:
        path = task["run"] / "kernel-backfill" / f"card-{row['physical_card']}" / row["case_id"] / "evidence.json"
        evidence = read_json(path)
        if evidence.get("classification") != "exclude_gtest_fill_ram_v1":
            raise ValueError(f"Trace helper classification is missing: {path}")
        kernels, _ = classify_kernels(evidence["all_device_kernels"])
        if kernels != evidence["kernels"]:
            raise ValueError(f"Operator kernel classification differs: {path}")
        row["kernel_trace"] = json.dumps(evidence["kernels"], separators=(",", ":"), sort_keys=True)
        row["kernel_trace_source"] = "cnperf_activity"
        if not has_kernel_trace(row):
            raise ValueError(f"Incomplete kernel coverage: {path}")
    assert original == [{key: value for key, value in row.items() if key not in {"kernel_trace", "kernel_trace_source"}} for row in rows]
    output = task["run"] / "labels.with-traces.csv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    # Publish only after the entire operator has trace evidence. Raw timing files stay archived.
    index = read_json(task["run"] / "index.json") if publish else None
    summary = read_json(task["run"] / (index["summary"] if publish else "summary.json"))
    summary.update(labels_with_kernel_trace=len(rows), trace_collector="cnperf_activity")
    summary_path = task["run"] / "summary.with-traces.json"
    write_json(summary_path, summary)
    if not publish:
        return output
    index.update(labels=output.name, summary=summary_path.name, protocol_complete=True, protocol_status="complete",
                 labels_with_kernel_trace=len(rows), trace_collector="cnperf_activity")
    write_json(task["run"] / "index.json", index)
    official = dict(index)
    for field in ("manifest", "labels", "observations", "summary"):
        official[field] = task["run"].name + "/" + index[field]
    write_json(task["run"].parent / "official.json", official)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument("--operator", action="append")
    parser.add_argument("--probe", action="store_true", help="Collect one case and keep all label indices unchanged")
    parser.add_argument("--run-dir", type=Path, help="Trace a raw timing run; leave index publication to benchmark.py")
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices) or any(card not in range(8) for card in args.devices):
        parser.error("Supply distinct physical cards within 0–7")
    if not os.environ.get("NEUWARE_HOME"):
        parser.error("Source the benchmark workspace env.sh before collecting traces")
    if args.run_dir:
        run_dir = args.run_dir.resolve()
        if run_dir.parent.name != "results" or run_dir.parent.parent.parent != ROOT.resolve():
            parser.error("--run-dir must be <operator>/results/<run-id> under this MLU-OPS library")
        dataset_path = run_dir / "index.json"
        operator = run_dir.parent.parent.name
        dataset = {"operators": {operator: {"labels": "labels.csv", "manifest": "cases.json",
                                           "observations": "observations.csv"}}}
    else:
        dataset_path = ROOT / "results/current.json"
        dataset = read_json(dataset_path)
    if args.operator and set(args.operator) - dataset["operators"].keys():
        parser.error("Unknown operator selection")
    tasks, groups = [], defaultdict(list)
    for operator, entry in sorted(dataset["operators"].items()):
        if args.operator and operator not in args.operator:
            continue
        if entry.get("protocol_complete"):
            continue
        task = prepare_task(operator, entry, dataset_path, args.workspace.resolve())
        task_rows = table(task["labels_path"])
        cards = task["protocol"]["devices"].split()
        expected = {(case["case_id"], card) for case in task["cases"] for card in cards}
        actual = {(row["case_id"], row["physical_card"]) for row in task_rows if row["correctness"] == "passed"}
        if (not expected or actual != expected or len(task_rows) != len(expected)
                or len({case["case_id"] for case in task["cases"]}) != len(task["cases"])
                or any(case["operator"] != operator for case in task["cases"])):
            raise ValueError(f"Incomplete or mismatched timing labels for {operator}")
        for case in task["cases"]:
            for card in sorted({int(row["physical_card"]) for row in task_rows if row["case_id"] == case["case_id"]}):
                if card not in args.devices:
                    parser.error(f"Include the original physical card {card} for {operator}")
                groups[card].append((task, case, card))
        tasks.append(task)
        if args.probe:
            task, case, card = next(iter(groups.values()))[0]
            with lock(args.workspace / f".kernel-trace-card-{card}.lock"):
                evidence = collect(task, case, card, args.workspace.resolve())
            print(json.dumps(evidence["kernels"], indent=2))
            print("PROBE PASSED. Inspect its kernel names before running the full backfill.")
            return 0
    if not tasks:
        print("No missing kernel traces in the selected operators")
        return 0

    def worker(entries):
        card = entries[0][2]
        with lock(args.workspace / f".kernel-trace-card-{card}.lock"):
            for task, case, card in entries:
                collect(task, case, card, args.workspace.resolve())

    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = [pool.submit(worker, entries) for entries in groups.values()]
        for future in as_completed(futures):
            future.result()
    if args.run_dir:
        for task in tasks:
            merge(task, publish=False)
        print("Run traces complete. Original timing files and published indices were preserved.")
        return 0
    with lock(ROOT / ".trace-index.lock"):
        dataset = read_json(dataset_path)
        for task in tasks:
            labels = merge(task)
            entry = dataset["operators"][task["operator"]]
            entry.update(labels=Path(os.path.relpath(labels, dataset_path.parent)).as_posix(),
                         protocol_complete=True, protocol_status="complete", labels_with_kernel_trace=entry["labels_count"])
        total = sum(entry["labels_count"] for entry in dataset["operators"].values() if entry["protocol_complete"])
        dataset["totals"].update(protocol_complete_labels=total, labels_pending_kernel_trace=dataset["totals"]["labels"] - total)
        dataset["protocol_complete"] = dataset["totals"]["labels_pending_kernel_trace"] == 0
        write_json(dataset_path, dataset)
    print("Kernel backfill complete. All original timing values were preserved.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
