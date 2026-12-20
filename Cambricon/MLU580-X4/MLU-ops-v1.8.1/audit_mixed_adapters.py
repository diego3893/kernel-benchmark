"""Check exported mixed DPS adapters independently of the benchmark's native wrapper."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
import torch_mlu

from mixed_common import OPS
from mixed_migration import ROOT, config_for, inputs_for, reference
from migration import DeviceMonitor, wait_idle, write


def load_entry(operator, variant):
    folder = "mlu_" if variant == "custom" else "official_"
    spec = importlib.util.spec_from_file_location(operator.name+"_"+variant, operator/folder/"adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def check(operator, entry, tensors, shapes):
    cpu_outputs = [torch.zeros(shape) for shape in shapes]
    expected = reference(operator)(*tensors, *cpu_outputs)
    expected = list(expected) if isinstance(expected, (tuple, list)) else [expected]
    device_inputs = [t.to("mlu") for t in tensors]
    outputs = [torch.full(shape, float("nan"), device="mlu") for shape in shapes]
    result = entry(*device_inputs, *outputs)
    torch.mlu.synchronize()
    returned = list(result) if isinstance(result, (tuple, list)) else [result]
    if len(returned) != len(outputs) or any(a is not b for a, b in zip(returned, outputs)):
        raise ValueError("DPS entry did not return the supplied outputs")
    error = 0.0
    for actual, target in zip(outputs, expected):
        actual = actual.cpu()
        torch.testing.assert_close(actual, target, atol=0.003, rtol=0.003)
        error = max(error, (actual-target).abs().max().item())
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["custom", "official"], required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("MLU_VISIBLE_DEVICES") != str(args.device):
        parser.error("Expose exactly the selected physical card")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wait_idle(args.device, args.output.with_suffix(".idle.log"))
    real_cdll = ctypes.CDLL
    if args.variant == "custom":
        def isolated_cdll(name, *a, **kw):
            text = str(name).lower()
            if any(part in text for part in ("official.so", "mluops", "cnnl")):
                raise RuntimeError("Custom adapter attempted to load an official library")
            return real_cdll(name, *a, **kw)
        ctypes.CDLL = isolated_cdll
    records = []
    monitor = DeviceMonitor(args.device, args.output.with_suffix(".monitor.jsonl"))
    monitor.start()
    try:
        for name in OPS:
            operator = ROOT/name
            entry = load_entry(operator, args.variant)
            for case in config_for(operator)["cases"]:
                monitor.check()
                error = check(operator, entry, inputs_for(operator, case), case["output_shapes"])
                records.append({"operator": name, "case_id": case["case_id"], "max_absolute_error": error})
            if name.startswith("dcn_"):
                for hi, wi, ci, co in ((3, 5, 4, 8), (5, 7, 8, 16)):
                    generator = torch.Generator().manual_seed(211+hi)
                    x = torch.randn(1, hi, wi, ci, generator=generator)
                    offset = torch.empty(1, hi, wi, 18).uniform_(-2.5, 2.5, generator=generator)
                    mask = torch.randn(1, hi, wi, 9, generator=generator)
                    weight = torch.randn(co, 3, 3, ci, generator=generator)
                    grad = torch.randn(1, hi, wi, co, generator=generator)
                    if name == "dcn_forward":
                        tensors = [x, offset, mask, weight, torch.randn(co, generator=generator)]
                        shapes = [[1, hi, wi, co]]
                    elif name == "dcn_backward_data":
                        tensors = [x, offset, weight, grad]
                        shapes = [list(x.shape), list(offset.shape)]
                    else:
                        tensors = [x, offset, mask, grad]
                        shapes = [list(weight.shape), [co]]
                    error = check(operator, entry, tensors, shapes)
                    records.append({"operator": name, "case_id": f"signed_boundary_{hi}_{wi}_{ci}_{co}",
                                    "max_absolute_error": error})
            # Signed data, non-square levels and channels spanning the 64-channel tile.
            if name.startswith("ms_deform_attn_"):
                for channels in (3, 65):
                    generator = torch.Generator().manual_seed(313+channels)
                    tensors = [torch.randn(1, 14, 2, channels, generator=generator),
                               torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
                               torch.tensor([0, 2], dtype=torch.int32),
                               torch.empty(1, 5, 2, 2, 2, 2).uniform_(-0.25, 1.25, generator=generator),
                               torch.randn(1, 5, 2, 2, 2, generator=generator)]
                    if name.endswith("backward"):
                        tensors.append(torch.randn(1, 5, 2, channels, generator=generator))
                        shapes = [list(t.shape) for t in (tensors[0], tensors[3], tensors[4])]
                    else:
                        shapes = [[1, 5, 2, channels]]
                    error = check(operator, entry, tensors, shapes)
                    records.append({"operator": name, "case_id": "boundary_channels_"+str(channels),
                                    "max_absolute_error": error})
        if args.variant == "custom" and "mixed_official_runtime" in sys.modules:
            raise ValueError("Official runtime imported by the custom adapter audit")
        monitor.stop()
        monitor.check()
        write(args.output, {"status": "PASSED", "variant": args.variant, "physical_card": args.device,
                            "checks": len(records), "records": records})
        print(json.dumps({"status": "PASSED", "variant": args.variant, "checks": len(records)}))
    finally:
        if monitor.thread.is_alive():
            monitor.stop()


if __name__ == "__main__":
    main()
