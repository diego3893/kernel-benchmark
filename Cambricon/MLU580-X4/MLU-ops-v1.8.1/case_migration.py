"""Build and prepare unverified per-case ports. No timing or acceptance side effects."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

from case_native import cases, tensor_type

ROOT = Path(__file__).resolve().parent


def build(root, workspace):
    from migration import UPSTREAM, build_commands, digest, isolation_report
    source = Path(os.environ.get("MLUOPS_SOURCE", os.environ.get("ZCX_MLU_OPS_SOURCE", workspace / "mlu-ops-v1.8.1")))
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM:
        raise ValueError("Unexpected MLU-OPS source revision")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--"], check=True)
    target = workspace / "build/migration" / root.name
    target.mkdir(parents=True, exist_ok=True)
    commands = build_commands(root, workspace)
    for command in commands:
        subprocess.run(command, check=True)
    sources = [root / name for name in ("cases.json", "mlu_/kernel.mlu", "mlu_/adapter.py",
               "official_/kernel.cpp", "official_/adapter.py", "torch_/ref.py")]
    sources += [ROOT / name for name in ("case_native.py", "case_official.h", "case_migration.py")]
    kernel = (root / "mlu_/kernel.mlu").read_text(encoding="utf-8")
    for header in ("case_bilinear.h", "case_polygon.h"):
        if f'#include "../../{header}"' in kernel:
            sources.append(ROOT / header)
    report = {"commands": commands, "upstream_commit": revision,
              "isolation": isolation_report(target / "custom.so"),
              "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
              "library_sha256": {p: digest(target / p) for p in ("custom.so", "official.so")}}
    (target / "build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def load_entry(path):
    spec = importlib.util.spec_from_file_location(path.parent.name + "_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def make_inputs(case):
    """Read explicit values first, then recreate uniform distributions using PyTorch's CPU RNG."""
    import torch
    path = ROOT / "cases" / case["case_path"]
    blocks = re.findall(r"(?ms)^input\s*\{(.*?)^\}", path.read_text(encoding="utf-8"))
    tensors = []
    if len(blocks) != len(case["inputs"]):
        raise ValueError(f"Unexpected input count in {path}")
    for spec, block in zip(case["inputs"], blocks):
        if spec["shape"] == [0]:
            continue
        dtype = tensor_type(spec["dtype"])
        values = re.findall(r"\bvalue_[fil]:\s*(\S+)", block)
        if values:
            cast = int if dtype in (torch.int32, torch.int64) else float
            x = torch.tensor(list(map(cast, values)), dtype=dtype).reshape(spec["shape"])
        else:
            fields = dict(re.findall(r"(\w+):\s*(\S+)", block))
            if fields.get("distribution") != "UNIFORM":
                raise ValueError(f"Unsupported input generator in {path}")
            # Some archived prototxt blocks specify only the double fields.
            suffix = "" if "lower_bound" in fields and "upper_bound" in fields else "_double"
            low, high = sorted(float(fields[k + suffix]) for k in ("lower_bound", "upper_bound"))
            rng = torch.Generator().manual_seed(int(fields.get("seed", 23)))
            x = torch.empty(spec["shape"], dtype=torch.float32).uniform_(low, high, generator=rng).to(dtype)
        tensors.append(x)
    return tensors


def prepare(operator, case_id, solution):
    """Return a bound zero-argument entry. Inputs and DPS outputs are allocated once."""
    import torch
    root = ROOT / operator
    case = cases(root)[case_id]
    inputs = make_inputs(case)
    if solution == "reference":
        fn = load_entry(root / "torch_/ref.py")
        params = {k: v for group in case["parameters"].values() for k, v in group.items()}
        return lambda: fn(*inputs, output_shape=case["output_shapes"][0], **params)
    import torch_mlu
    folder = {"official": "official_", "custom": "mlu_"}[solution]
    fn = load_entry(root / folder / "adapter.py")
    tensors = [x.to("mlu:0") for x in inputs]
    for output in case["outputs"]:
        dtype = tensor_type(output["dtype"])
        tensors.append(torch.empty(output["shape"], device="mlu:0", dtype=dtype))
    return lambda: fn(*tensors, case_id=case_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build registered case kernels only")
    parser.add_argument("operator", choices=json.loads((ROOT / "local_ports.json").read_text())["operators"])
    parser.add_argument("--workspace", type=Path, default=Path(os.environ.get("BENCH_WORKSPACE", ROOT.parents[3])))
    args = parser.parse_args()
    build(ROOT / args.operator, args.workspace.resolve())
