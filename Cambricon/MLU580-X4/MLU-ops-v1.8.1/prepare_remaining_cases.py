#!/usr/bin/env python3
"""Prepare one benchmark manifest per remaining MLU-OPS v1.8.1 GTest operator."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

from generate_cases import OPERATORS
from missing_operator_cases import seed_cases


COMMIT = "9b0c8565f28ba8313cf0e6895133f3c69c305dd3"
PROTO = "test/mlu_op_gtest/pb_gtest/mlu_op_test_proto"
ZOO = Path("test/mlu_op_gtest/pb_gtest/src/zoo")
API = r"mluOp[A-Z]\w*"
API_DEFINITION = re.compile(rf"\bmluOpStatus_t\s+(?:MLUOP_WIN_API\s+)?({API})\s*\(")
OPERATOR_CALL = re.compile(rf"\b({API})\s*\(")
SETUP_CALL = re.compile(r"mluOp(?:Create|Destroy|Set|Get(?!IndicePairs$)|Make)")
FIXED_API = {"sync_batchnorm_stats": "mluOpSyncBatchNormStats_v2"}
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*\Z")
NON_TIMED_CASES = {("box_iou_rotated", "case_zero_element"): "zero-element early return"}
DTYPES = {"FLOAT": "fp32", "HALF": "fp16", "BFLOAT16": "bf16", "DOUBLE": "fp64"}


def git(root, *args):
    process = subprocess.run(
        ["git", "-c", "core.longpaths=true", "-C", str(root), *args],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    return process.stdout.strip()


def node_class(source):
    schema = source / PROTO
    pinned = git(source, "rev-parse", f"HEAD:{PROTO}")
    if not (schema / "mlu_op_test.proto").is_file() or git(schema, "rev-parse", "HEAD") != pinned:
        raise ValueError("Initialize the pinned schema with git submodule update --init from the upstream checkout")
    git(schema, "diff", "--quiet", "HEAD", "--")
    with TemporaryDirectory() as temporary:
        subprocess.run([
            sys.executable, "-m", "grpc_tools.protoc", f"-I{schema}", f"--python_out={temporary}",
            str(schema / "mlu_op_test.proto"),
        ], check=True)
        return runpy.run_path(str(Path(temporary) / "mlu_op_test_pb2.py"))["Node"]


def discover(source):
    tracked = [Path(path) for path in git(source, "ls-tree", "-r", "--name-only", "HEAD", "--",
                                         ZOO.as_posix(), "kernels").splitlines()]
    implementations = defaultdict(set)
    fixtures = defaultdict(list)
    executors = {}
    for path in tracked:
        if path.parts[0] == "kernels":
            if path.suffix == ".cpp":
                for api in API_DEFINITION.findall((source / path).read_text(encoding="utf-8")):
                    implementations[api].add(path.parent.as_posix())
            continue
        operator = path.relative_to(ZOO).parts[0]
        if path == ZOO / operator / f"{operator}.cpp":
            executors[operator] = path
        elif path.suffix in {".prototxt", ".pb"}:
            fixtures[operator].append(path)
    return executors, fixtures, implementations


def api_metadata(source, executor, implementations):
    code = (source / executor).read_text(encoding="utf-8")
    timing = re.findall(r"interface_timer_\.start\(\);(.*?)interface_timer_\.stop\(\);", code, re.S)
    candidates = {api for api in implementations if not SETUP_CALL.match(api)}
    timed = candidates.intersection(OPERATOR_CALL.findall("\n".join(timing)))
    apis = sorted(timed or candidates.intersection(OPERATOR_CALL.findall(code)))
    if executor.stem in FIXED_API:
        # This executor contains both branches of a compile-time #if 1.
        apis = [FIXED_API[executor.stem]]
    if not apis:
        raise ValueError(f"Could not locate an MLU-OPS implementation for {executor.as_posix()}")
    return ";".join(apis), ";".join(sorted(set().union(*(implementations[api] for api in apis))))


def tensor_features(tensor):
    fields = tensor.DESCRIPTOR.fields_by_name
    dtype = fields["dtype"].enum_type.values_by_number[tensor.dtype].name.removeprefix("DTYPE_")
    layout = fields["layout"].enum_type.values_by_number[tensor.layout].name.removeprefix("LAYOUT_")
    return {"id": tensor.id, "dtype": DTYPES.get(dtype, dtype.lower()), "layout": layout,
            "shape": list(tensor.shape.dims), "stride": list(tensor.shape.dim_stride)}


def describe(node, path, data, operator, source_case, api, implementation):
    if node.op_name != operator or not node.IsInitialized():
        raise ValueError(f"Invalid {operator} fixture {path}: op_name={node.op_name}, "
                         f"required fields missing={node.FindInitializationErrors()}")
    if any(tensor.path for tensor in (*node.input, *node.output)):
        raise ValueError(f"Fixture refers to external tensor data: {path}")
    inputs = [tensor_features(tensor) for tensor in node.input]
    outputs = [tensor_features(tensor) for tensor in node.output]
    tensors = [tensor for tensor in (*inputs, *outputs) if tensor["id"] != "NULL"]
    return {
        "case_id": path.stem, "operator": operator, "case_path": path.as_posix(),
        "dtype": "+".join(sorted({tensor["dtype"] for tensor in tensors})),
        "layout": "+".join(sorted({tensor["layout"] for tensor in tensors})), "tile": None,
        "input_shapes": [tensor["shape"] for tensor in inputs],
        "output_shapes": [tensor["shape"] for tensor in outputs], "inputs": inputs, "outputs": outputs,
        "api": api, "source_dir": implementation,
        "case_origin": "upstream" if source_case else "generated",
        "upstream_case": source_case, "case_sha256": hashlib.sha256(data).hexdigest(),
    }


def json_bytes(value):
    return (json.dumps(value, indent=2) + "\n").encode("utf-8")


def same_content(path, data):
    return path.read_bytes().replace(b"\r\n", b"\n") == data


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    except FileExistsError:
        if not same_content(path, data):
            raise ValueError(f"Refusing to overwrite a different existing file: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def prepare(source, output, dry_run, text_format):
    if git(source, "rev-parse", "HEAD") != COMMIT:
        raise ValueError(f"Expected MLU-OPS v1.8.1 at {COMMIT}")
    git(source, "diff", "--quiet", "HEAD", "--", "kernels", ZOO.as_posix())
    Node = node_class(source)
    executors, fixtures, implementations = discover(source)
    seeds = defaultdict(list)
    for operator, case_id, data in seed_cases():
        seeds[operator].append((case_id, data, None, ".prototxt"))

    files, coverage = {}, {}
    for operator in sorted(set(executors) - set(OPERATORS)):
        api, implementation = api_metadata(source, executors[operator], implementations)
        excluded = {}
        cases = []
        for path in fixtures[operator]:
            reason = NON_TIMED_CASES.get((operator, path.stem))
            if reason or "invalid" in path.name:
                excluded[path.as_posix()] = reason or "excluded by GTest's filename filter"
                continue
            cases.append((path.stem, (source / path).read_bytes(), path.as_posix(), path.suffix))
        if not cases:
            cases = seeds[operator]

        manifest, ids = [], set()
        for case_id, data, source_case, suffix in cases:
            if not NAME.fullmatch(case_id) or case_id in ids:
                raise ValueError(f"Invalid or duplicate GTest case ID: {operator}/{case_id}")
            node = Node()
            if suffix == ".pb":
                node.ParseFromString(data)
                data = text_format.MessageToString(node).encode("utf-8")
            else:
                data = data.replace(b"\r\n", b"\n")
                text_format.Parse(data.decode("utf-8-sig"), node)
            if node.valid.strip().lower() != "true":
                excluded[source_case or case_id] = f"fixture valid={node.valid!r}"
                continue
            path = Path(operator, "test_case", f"{case_id}.prototxt")
            manifest.append(describe(node, path, data, operator, source_case, api, implementation))
            files[output / "cases" / path] = data
            ids.add(case_id)

        if not manifest:
            raise ValueError(f"No usable GTest cases for {operator}")
        files[output / operator / "cases.json"] = json_bytes(manifest)
        upstream = sum(row["case_origin"] == "upstream" for row in manifest)
        coverage[operator] = {"executor": executors[operator].as_posix(), "upstream": upstream,
                              "generated": len(manifest) - upstream, "excluded": excluded}

    summary = {"mlu_ops_commit": COMMIT, "existing_operators": sorted(OPERATORS), "operators": coverage}
    files[output / "case_coverage.json"] = json_bytes(summary)
    for path, data in files.items():
        if path.exists() and not same_content(path, data):
            raise ValueError(f"Refusing to overwrite a different existing file: {path}")
    if not dry_run:
        for path, data in files.items():
            if not path.exists():
                publish(path, data)
    upstream = sum(row["upstream"] for row in coverage.values())
    generated = sum(row["generated"] for row in coverage.values())
    print(f"{'Planned' if dry_run else 'Prepared'} {len(coverage)} operators: "
          f"{upstream} upstream cases and {generated} generated cases")
    print(f"{'Report destination' if dry_run else 'Coverage report'}: {output / 'case_coverage.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pinned upstream MLU-OPS git checkout with its schema submodule")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent,
                        help="MLU-OPS benchmark directory (default: beside this script)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and count cases without writing the output")
    args = parser.parse_args()
    try:
        from google.protobuf import message, text_format
        import grpc_tools.protoc
    except ImportError:
        parser.exit(1, "Install the case-generation dependency with: python -m pip install grpcio-tools\n")
    try:
        prepare(args.source.resolve(), args.output.resolve(), args.dry_run, text_format)
    except (ValueError, OSError, subprocess.CalledProcessError, message.DecodeError, text_format.ParseError) as error:
        detail = error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) and error.stderr else str(error)
        parser.exit(1, f"{detail}\n")


if __name__ == "__main__":
    main()
