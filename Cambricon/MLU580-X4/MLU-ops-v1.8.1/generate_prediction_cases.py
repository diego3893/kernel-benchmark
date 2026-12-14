#!/usr/bin/env python3
"""Generate twelve prediction configurations per remaining MLU-OPS operator."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from generate_cases import OPERATORS
from missing_operator_cases import seed_cases
from prediction_case_profiles import configure, enum, DATA_FIELDS
from prepare_remaining_cases import (
    COMMIT, api_metadata, describe, discover, git, json_bytes, node_class, publish,
)


COUNT = 12


def template_cases(source, Node, text_format):
    executors, fixtures, implementations = discover(source)
    seeds = defaultdict(list)
    for operator, _, data in seed_cases():
        seeds[operator].append(data)
    templates = {}
    for operator in sorted(set(executors) - set(OPERATORS)):
        candidates = fixtures[operator]
        if candidates:
            path = candidates[0]
            data = (source / path).read_bytes()
        else:
            path, data = None, seeds[operator][0]
        node = Node()
        if path and path.suffix == ".pb":
            node.ParseFromString(data)
        else:
            text_format.Parse(data.decode("utf-8-sig"), node)
        api, implementation = api_metadata(source, executors[operator], implementations)
        templates[operator] = node, path.as_posix() if path else None, api, implementation
    return templates


def validate(node):
    if not node.IsInitialized():
        raise ValueError(f"Missing required fields: {node.FindInitializationErrors()}")
    for tensor in (*node.input, *node.output):
        if tensor.id == "NULL":
            continue
        if not tensor.shape.dims or any(size <= 0 for size in tensor.shape.dims):
            raise ValueError(f"Nonpositive tensor dimensions in {tensor.id}")
        count = math.prod(tensor.shape.dims)
        if count > 16 * 1024 * 1024:
            raise ValueError(f"Tensor exceeds the 16M-element generation limit: {tensor.id}")
        values = [list(getattr(tensor, field)) for field in DATA_FIELDS[:6]]
        for data in values:
            if data and len(data) != count:
                raise ValueError(f"Explicit data length mismatch in {tensor.id}: {len(data)} != {count}")
        if tensor.path:
            raise ValueError(f"External data file in {tensor.id}")


def generate(source, root, selected, dry_run, text_format):
    from google.protobuf.json_format import MessageToDict

    if git(source, "rev-parse", "HEAD") != COMMIT:
        raise ValueError(f"Expected the v1.8.1 checkout at {COMMIT}")
    git(source, "diff", "--quiet", "HEAD", "--", "kernels", "test/mlu_op_gtest/pb_gtest/src/zoo")
    Node = node_class(source)
    templates = template_cases(source, Node, text_format)
    operators = sorted(set(selected or templates))
    unknown = set(operators) - templates.keys()
    if unknown:
        raise ValueError(f"Unknown remaining operators: {sorted(unknown)}")
    fixtures, manifests, report = {}, {}, {}
    for operator in operators:
        template, original, api, implementation = templates[operator]
        rows, signatures = [], set()
        for index in range(COUNT):
            node = Node()
            node.CopyFrom(template)
            configure(node, index)
            node.device = enum(node, "device", "CPU")
            node.test_param.baseline_device = enum(node.test_param, "baseline_device", "CPU")
            if not node.test_param.error_func and not node.evaluation_criterion:
                node.test_param.error_func.extend([enum(node.test_param, "error_func", "DIFF1"),
                                                   enum(node.test_param, "error_func", "DIFF2")])
                node.test_param.error_threshold.extend([0.003, 0.003])
            # Shape changes invalidate stored expected outputs. Let GTest recompute them.
            for output in node.output:
                for field in (*DATA_FIELDS, "random_data"):
                    output.ClearField(field)
            validate(node)
            data = text_format.MessageToString(node).encode("utf-8")
            digest = hashlib.sha256(data).hexdigest()
            if digest in signatures:
                raise ValueError(f"Duplicate configuration for {operator}, variant {index}")
            signatures.add(digest)
            case_id = f"prediction_{operator}_{index:02d}_{digest[:8]}"
            relative = Path(operator, "test_case", case_id + ".prototxt")
            row = describe(node, relative, data, operator, None, api, implementation)
            params = {field.name: MessageToDict(value, preserving_proto_field_name=True)
                      for field, value in node.ListFields()
                      if field.name.endswith("_param") and field.name not in {"test_param", "handle_param"}}
            row.update(prediction_variant=index, template_upstream_case=original,
                       parameters=params, validation="protobuf_and_shape_checked_device_pending")
            rows.append(row)
            fixtures[root / "cases" / relative] = data
        manifests[root / operator / "cases.json"] = json_bytes(rows)
        report[operator] = {"cases": len(rows), "dtype_combinations": sorted({row["dtype"] for row in rows}),
                            "template": original, "validation": "device_pending"}
        print(f"{operator}: {len(rows)} configurations", flush=True)

    # Validate the full plan before publishing any input or changing a manifest.
    for path, data in fixtures.items():
        if path.exists() and path.read_bytes().replace(b"\r\n", b"\n") != data:
            raise ValueError(f"Existing generated fixture has changed: {path}")
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
        lock = root / ".prediction-case.lock"
        with lock.open("x", encoding="utf-8") as stream:
            stream.write(str(os.getpid()))
        try:
            for path, data in fixtures.items():
                if not path.exists():
                    publish(path, data)
            for path, data in manifests.items():
                if path.exists():
                    old = path.read_bytes()
                    if old.replace(b"\r\n", b"\n") == data:
                        continue
                    backup = root / "case_manifest_history" / path.parent.name / (hashlib.sha256(old).hexdigest() + ".json")
                    if not backup.exists():
                        publish(backup, old)
                path.parent.mkdir(parents=True, exist_ok=True)
                staged = path.with_name("cases.prediction.tmp")
                staged.write_bytes(data)
                staged.replace(path)
            coverage = root / "prediction_case_coverage.json"
            history = json.loads(coverage.read_text()) if coverage.exists() else {"mlu_ops_commit": COMMIT, "operators": {}}
            history["operators"].update(report)
            staged = coverage.with_suffix(".tmp")
            staged.write_bytes(json_bytes(history))
            staged.replace(coverage)
        finally:
            lock.unlink()
    print(f"{'Planned' if dry_run else 'Generated'} {len(operators)} operators, {len(fixtures)} cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned v1.8.1 upstream checkout with initialized schema submodule")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--operator", action="append", help="Generate one remaining operator (repeatable)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        from google.protobuf import text_format
        import grpc_tools.protoc
    except ImportError:
        parser.exit(1, "Install generation dependencies with: python -m pip install grpcio-tools\n")
    try:
        generate(args.source.resolve(), args.output.resolve(), args.operator, args.dry_run, text_format)
    except (ValueError, OSError, subprocess.CalledProcessError, text_format.ParseError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
