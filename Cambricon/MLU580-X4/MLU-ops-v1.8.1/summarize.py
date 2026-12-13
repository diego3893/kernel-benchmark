#!/usr/bin/env python3
"""Validate a complete case/card grid and build latency labels from GTest XML."""

import argparse
import csv
import json
import math
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path


DEVICE = "MLU580-X4"
SOURCES = {
    "abs": ("mluOpAbs", "kernels/abs"),
    "sqrt": ("mluOpSqrt", "kernels/sqrt"),
    "nms_rotated": ("mluOpNmsRotated", "kernels/nms_rotated"),
    "ms_deform_attn_forward": ("mluOpMsDeformAttnForward", "kernels/ms_deform_attn/ms_deform_attn_forward"),
}


def read_xml(path):
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as error:
        print(f"Unavailable XML: {path}: {error}")
        return {}
    records = {}
    for test in root.iter("testcase"):
        props = {prop.attrib["name"]: prop.attrib.get("value", "") for prop in test.iter("property")}
        case_id = Path(props.get("caseId", props.get("case_path", ""))).stem
        if not case_id:
            continue
        if case_id in records:
            raise ValueError(f"Duplicate case ID in {path}: {case_id}")
        passed = (test.attrib.get("status") == "run"
                  and all(test.find(tag) is None for tag in ("failure", "error", "skipped")))
        records[case_id] = (passed, props)
    return records


def metric(properties, key, *, positive=False):
    try:
        value = float(properties.get(key, "nan"))
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        return None
    return value


def csv_file(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def packed(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def read_dispatch(path, card, expected_ids):
    launches = defaultdict(list)
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                name = row["case_id"]
                if name not in expected_ids or row["physical_card"] != card or not row["kernel"]:
                    raise ValueError(f"Unexpected dispatch record in {path}: {row}")
                launches[name].append({"kernel": row["kernel"], "dispatch_detail": row["dispatch_detail"]})
    return launches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args().run_dir
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    protocol = dict(line.split("=", 1) for line in (run_dir / "protocol.txt").read_text().splitlines())
    total_batches = int(protocol["batches"])
    expected_ids = {row["case_id"] for row in manifest}
    if not expected_ids or len(expected_ids) != len(manifest):
        raise ValueError("Manifest is empty or contains duplicate case IDs")

    labels, observations, excluded = [], [], []
    for card in protocol["devices"].split():
        card_dir = run_dir / f"card-{card}"
        warmup = read_xml(card_dir / "warmup.xml")
        trace_path = card_dir / "trace.xml"
        traces = read_xml(trace_path) if trace_path.exists() else {}
        dispatch = read_dispatch(card_dir / "dispatch.csv", card, expected_ids)
        xml_paths = [card_dir / f"batch-{index:02d}.xml" for index in range(1, total_batches + 1)]
        batch_results = [read_xml(path) for path in xml_paths]
        for batch, rows in enumerate([warmup, *batch_results]):
            unexpected = set(rows) - expected_ids
            if unexpected:
                raise ValueError(f"Unexpected cases on card {card}, batch {batch}: {sorted(unexpected)}")
        for case in manifest:
            name, op = case["case_id"], case["operator"]
            latency_values, interface_values = [], []
            reasons = [] if warmup.get(name, (False, {}))[0] else ["warmup_missing_or_failed"]
            for index, (path, case_results) in enumerate(zip(xml_paths, batch_results), start=1):
                passed, props = case_results.get(name, (False, {}))
                latency = metric(props, "hardware_time_mlu", positive=True)
                interface = metric(props, "interface_time_mlu", positive=True)
                status = ("missing" if name not in case_results else "failed" if not passed
                          else "invalid_latency" if latency is None else "passed")
                if status == "passed":
                    latency_values.append(latency)
                    if interface is not None:
                        interface_values.append(interface)
                else:
                    reasons.append(f"batch_{index}:{status}")
                observations.append({"case_id": name, "operator": op, "physical_card": card, "batch": index,
                                     "status": status, "device_mean_us": latency, "interface_mean_us": interface,
                                     "device_cv": metric(props, "hardware_time_cv_mlu"),
                                     "workspace_bytes": metric(props, "workspace_size_mlu"),
                                     "raw_xml": path.relative_to(run_dir).as_posix()})
            if reasons:
                excluded.append({"case_id": name, "operator": op, "physical_card": card,
                                 "valid_batches": len(latency_values), "reason": ";".join(reasons)})
                continue

            trace_passed, trace_props = traces.get(name, (False, {}))
            trace_value = trace_props.get("kernel_names_mlu", "") if trace_passed else ""
            if trace_value in ("{}", "[]"):
                trace_value = ""
            trace_source = "gtest_cnpapi" if trace_value else ""
            if name in dispatch:
                trace_source = "separate_dispatch_log"
                trace_value = packed(dispatch[name])
            median = statistics.median(latency_values)
            api, source = SOURCES.get(op, (case.get("api", ""), case.get("source_dir", "")))
            labels.append({"case_id": name, "operator": op, "dtype": case["dtype"], "layout": case["layout"],
                           "physical_card": card, "device": DEVICE, "mlu_ops_commit": protocol["commit"],
                           "api": api, "source_dir": source, "kernel_trace": trace_value,
                           "kernel_trace_source": trace_source, "tile": case["tile"],
                           "input_shapes": packed(case["input_shapes"]), "output_shapes": packed(case["output_shapes"]),
                           "features": packed(case), "device_latency_us": median,
                           "interface_median_us": statistics.median(interface_values) if interface_values else None,
                           "batch_min_us": min(latency_values), "batch_max_us": max(latency_values),
                           "batch_spread_fraction": (max(latency_values) - min(latency_values)) / median,
                           "batch_means_us": packed(latency_values), "batches": total_batches,
                           "calls_per_batch": int(protocol["repeat"]), "correctness": "passed"})

    csv_file(run_dir / "labels.csv", (
        "case_id", "operator", "dtype", "layout", "physical_card", "device", "mlu_ops_commit", "api",
        "source_dir", "kernel_trace", "kernel_trace_source", "tile", "input_shapes", "output_shapes", "features", "device_latency_us",
        "interface_median_us", "batch_min_us", "batch_max_us", "batch_spread_fraction", "batch_means_us",
        "batches", "calls_per_batch", "correctness"), labels)
    csv_file(run_dir / "observations.csv", (
        "case_id", "operator", "physical_card", "batch", "status", "device_mean_us", "interface_mean_us",
        "device_cv", "workspace_bytes", "raw_xml"), observations)
    csv_file(run_dir / "excluded.csv", ("case_id", "operator", "physical_card", "valid_batches", "reason"), excluded)
    summary = {
        "cases": len(manifest), "physical_cards": protocol["devices"].split(), "observations": len(observations),
        "valid_labels": len(labels), "excluded_labels": len(excluded),
        "valid_by_operator": dict(Counter(row["operator"] for row in labels)),
        "labels_with_kernel_trace": sum(bool(row["kernel_trace"]) for row in labels),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 1 if excluded else 0


if __name__ == "__main__":
    raise SystemExit(main())
