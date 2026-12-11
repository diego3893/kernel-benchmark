#!/usr/bin/env python3
"""Generate the pinned A100 GEMM case matrix."""

import json
from pathlib import Path


SHAPES = ((128, 128, 128), (512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048),
          (64, 1024, 512), (32, 2048, 1024), (256, 1536, 768), (514, 258, 130))
BATCH_SHAPES = ((64, 128, 128), (256, 256, 128), (128, 512, 256))
REPRESENTATIVE = ((512, 512, 512), (1024, 1024, 1024), (64, 1024, 512))
DTYPES = ("f16", "bf16", "f32")


def make_case(library, dtype, shape, batch=1, tile=None, purpose="shape"):
    m, n, k = shape
    operation = (("gemm" if batch == 1 else "batched_gemm") if library == "cutlass"
                 else ("mm" if batch == 1 else "bmm"))
    case_id = f"{library}_{operation}_{dtype}_{m}x{n}x{k}_b{batch}"
    name, alignment, stages = None, None, None
    if tile is not None:
        tile_size = "x".join(map(str, tile))
        case_id += f"_tile{tile_size}"
        kernel_tile = f"{tile[0]}x{tile[1]}_{tile[2]}"
        if dtype == "f32":
            alignment, stages = 1, 5
            name = f"cutlass_simt_sgemm_{kernel_tile}x{stages}_tn_align{alignment}"
        else:
            alignment, stages = (8 if all(dim % 8 == 0 for dim in shape) else 2), 3
            name = f"cutlass_tensorop_s16816gemm_{dtype}_{kernel_tile}x{stages}_tn_align{alignment}"
    return {"case_id": case_id, "library": library, "operation": operation, "dtype": dtype,
            "m": m, "n": n, "k": k, "batch_count": batch, "layout_a": "row", "layout_b": "column",
            "layout_out": "column" if library == "cutlass" else "row",
            "output_dtype": "f32" if library == "cutlass" else dtype, "kernel_filter": name,
            "tile": tile, "alignment": alignment, "stages": stages, "sweep": purpose}


def cases():
    for dtype in DTYPES:
        base = (128, 128, 8 if dtype == "f32" else 32)
        extra = ((128, 64, 8), (64, 128, 8)) if dtype == "f32" else ((256, 128, 32), (128, 256, 32))
        for shape in SHAPES:
            yield make_case("cutlass", dtype, shape, tile=base)
        for shape in REPRESENTATIVE:
            for variant in extra:
                yield make_case("cutlass", dtype, shape, tile=variant, purpose="tile")
        if dtype != "f32":
            for shape in BATCH_SHAPES:
                for batch in (2, 8, 32):
                    yield make_case("cutlass", dtype, shape, batch, tile=base, purpose="batch")
    for dtype in DTYPES[:2]:
        for shape in SHAPES:
            yield make_case("flaggems", dtype, shape)
        for shape in BATCH_SHAPES:
            for batch in (2, 8, 32):
                yield make_case("flaggems", dtype, shape, batch, purpose="batch")


if __name__ == "__main__":
    root = Path(__file__).parent
    matrix = list(cases())
    families = {"cutlass": ("CUTLASS", ("gemm", "batched_gemm")),
                "flaggems": ("FlagGems", ("mm", "bmm"))}
    for library, (family, operations) in families.items():
        for operation in operations:
            matched = [c for c in matrix if c["library"] == library and c["operation"] == operation]
            path = root / family / operation / "cases.json"
            path.write_bytes((json.dumps(matched, indent=2) + "\n").encode())
