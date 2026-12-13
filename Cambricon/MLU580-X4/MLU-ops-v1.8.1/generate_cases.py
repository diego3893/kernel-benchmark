#!/usr/bin/env python3
"""Generate deterministic MLU-OPS v1.8.1 GTest inputs and their manifest."""

import argparse
import json
from pathlib import Path


OPERATORS = ("abs", "sqrt", "nms_rotated", "ms_deform_attn_forward")
UNARY_SIZES = (257, 4096, 16384, 65536, 262144, 1048576, 1048579, 4194304)
NMS_SIZES = (32, 64, 128, 256, 512, 1024)
ATTENTION_LEVELS = ((32, 32), (16, 16), (8, 8), (4, 4))
SEED = 23

CPU_DIFF = """test_param {
  error_func: DIFF1
  error_func: DIFF2
  error_threshold: 0.003
  error_threshold: 0.003
  baseline_device: CPU
}"""


def tensor(role, name, dims, dtype, *, layout="ARRAY", random=None, values=None):
    lines = [f'{role} {{', f'  id: "{name}"', '  shape {']
    lines.extend(f"    dims: {dim}" for dim in dims)
    lines.extend(("  }", f"  layout: LAYOUT_{layout}", f"  dtype: DTYPE_{dtype}"))
    if random is not None:
        seed, lo, hi = random
        lines.extend(("  random_data {", f"    seed: {seed}", f"    lower_bound: {lo}",
                      f"    upper_bound: {hi}", "    distribution: UNIFORM", "  }"))
    if values is not None:
        field = "value_l" if dtype == "INT32" else "value_f"
        lines.extend(f"  {field}: {value:.9g}" for value in values)
    return "\n".join((*lines, "}"))


def unary_cases():
    for op, lo in (("abs", -2), ("sqrt", 0.125)):
        for dtype, label in (("FLOAT", "fp32"), ("HALF", "fp16")):
            sizes = UNARY_SIZES[:-1] if (op, dtype) == ("abs", "HALF") else UNARY_SIZES
            for n in sizes:
                yield op, f"{op}_{label}_n{n}", {
                    "dtype": label, "sweep": "num_elements", "num_elements": n,
                    "input_shapes": [[n]], "output_shapes": [[n]],
                    "input_distribution": {"uniform": [lo, 2], "seed": SEED},
                }, [tensor("input", "input", [n], dtype, random=(SEED, lo, 2)),
                    tensor("output", "output", [n], dtype), CPU_DIFF]


def nms_cases():
    for n in NMS_SIZES:
        for overlap, group_size in (("disjoint", 1), ("clustered", 8)):
            boxes = []
            for i in range(n):
                group, offset = divmod(i, group_size)
                x = 32 + 64 * (group % 32) + offset / 32
                y = 32 + 64 * (group // 32) + offset / 32
                boxes.extend((x, y, 20, 12, 0.2))
            # Unique, descending scores shared by both overlap regimes.
            denominator = 2 ** (n - 1).bit_length()
            scores = [(n - i) / denominator for i in range(n)]
            yield "nms_rotated", f"nms_rotated_n{n}_{overlap}", {
                "dtype": "fp32", "sweep": "candidates_and_overlap", "candidates": n,
                "overlap": overlap, "cluster_size": group_size, "expected_kept": n // group_size,
                "iou_threshold": 0.5, "box_wh_angle_rad": [20, 12, 0.2],
                "score_distribution": {"order": "descending_unique", "range": [scores[-1], scores[0]]},
                "input_shapes": [[n, 5], [n]], "output_shapes": [[n], [1]],
                "input_dtypes": ["fp32", "fp32"], "output_dtypes": ["int32", "int32"],
            }, ["device: CPU", tensor("input", "input1", [n, 5], "FLOAT", values=boxes),
                tensor("input", "input2", [n], "FLOAT", values=scores),
                tensor("output", "output1", [n], "INT32"), tensor("output", "output2", [1], "INT32"),
                "evaluation_criterion: DIFF3\nevaluation_threshold: 0.0",
                "nms_rotated_param { iou_threshold: 0.5 }", "handle_param { round_mode: ROUND_OFF_ZERO }"]


def attention_cases():
    batch, heads, channels, im2col_step = 1, 8, 32, 1
    levels = len(ATTENTION_LEVELS)
    starts, total = [], 0
    for h, w in ATTENTION_LEVELS:
        starts.append(total)
        total += h * w
    settings = [(q, 4, "queries") for q in (1, 17, 64, 128, 300, 512, 1024)]
    settings.extend((128, p, "sampling_points") for p in (1, 2, 8, 16))
    for q, p, sweep in settings:
        shapes = [[batch, total, heads, channels], [levels, 2], [levels],
                  [batch, q, heads, levels, p, 2], [batch, q, heads, levels, p]]
        out_shape = [batch, q, heads, channels]
        spatial_values = [dim for level in ATTENTION_LEVELS for dim in level]
        yield "ms_deform_attn_forward", f"ms_deform_attn_forward_q{q}_p{p}", {
            "dtype": "fp32", "sweep": sweep, "queries": q, "points_per_level": p,
            "spatial_shapes_hw": ATTENTION_LEVELS, "level_start_index": starts,
            "attention_heads": heads, "channels_per_head": channels, "batch_size": batch,
            "im2col_step": im2col_step, "input_shapes": shapes, "output_shapes": [out_shape],
            "input_dtypes": ["fp32", "int32", "int32", "fp32", "fp32"], "output_dtypes": ["fp32"],
            "input_distribution": {"value": [SEED, 0, 0.01], "locations": [SEED + 1, 0.05, 0.95],
                                   "weights_unnormalized": [SEED + 2, 0.05, 1]},
        }, [tensor("input", "data_value", shapes[0], "FLOAT", random=(SEED, 0, 0.01)),
            tensor("input", "data_spatial_shapes", shapes[1], "INT32", values=spatial_values),
            tensor("input", "level_start_index", shapes[2], "INT32", values=starts),
            tensor("input", "data_sampling_loc", shapes[3], "FLOAT", random=(SEED + 1, 0.05, 0.95)),
            tensor("input", "data_attn_weight", shapes[4], "FLOAT", random=(SEED + 2, 0.05, 1)),
            tensor("output", "data_col", out_shape, "FLOAT"),
            f"ms_deform_attn_forward_param {{ im2col_step: {im2col_step} }}", CPU_DIFF]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")
    records = []
    for make_cases in (unary_cases, nms_cases, attention_cases):
        for op, name, features, blocks in make_cases():
            relpath = Path(op) / "test_case" / f"{name}.prototxt"
            target = args.output / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes("\n".join((f'op_name: "{op}"', *blocks, "")).encode("utf-8"))
            records.append({"case_id": name, "operator": op, "case_path": relpath.as_posix(),
                            "layout": "ARRAY", "tile": None, **features})
    (args.output / "manifest.json").write_bytes((json.dumps(records, indent=2) + "\n").encode("utf-8"))
    print(f"Generated {len(records)} cases in {args.output}")


if __name__ == "__main__":
    main()
