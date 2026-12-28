"""DPS entry points for the exact configurations in each operator's cases.json."""
import atexit
import ctypes as ct
import json
import os
from functools import lru_cache
from pathlib import Path

P = ct.c_void_p
I = ct.c_int
F = ct.c_float
TYPES = ("fp32", "fp16", "int32", "int64", "bool", "bf16", "complex_float")
LAYOUTS = ("ARRAY", "NHWC", "NCHW", "NC")


def tensor_type(name):
    import torch
    return (torch.float32, torch.float16, torch.int32, torch.int64, torch.bool,
            torch.bfloat16, torch.complex64)[TYPES.index(name)]


@lru_cache(None)
def cases(root):
    rows = json.loads((root / "cases.json").read_text(encoding="utf-8"))
    if root.name == "nms_rotated":
        for row in rows:
            for key in ("inputs", "outputs"):
                row[key] = [dict(shape=shape, layout="ARRAY", stride=[],
                                 dtype="fp32" if key == "inputs" else "int32")
                            for shape in row[key[:-1] + "_shapes"]]
            row["parameters"] = {"nms_rotated_param": {"iou_threshold": row["iou_threshold"]}}
    return {r["case_id"]: r for r in rows}


def specs(case):
    # Logspace's GTest NULL input has no corresponding device tensor.
    return [x for x in case["inputs"] if x["shape"] != [0]] + case["outputs"]


def attributes(case):
    groups = case["parameters"]
    if "get_indice_pairs_param" in groups:
        return groups["get_indice_pairs_param"]["input_space"]
    values = {
        "border_align_param": ("pool_size",),
        "rotated_feature_align_forward_param": ("spatial_scale", "points"),
        "rotated_feature_align_backward_param": ("spatial_scale", "points"),
        "roialign_param": ("spatial_scale", "sampling_ratio", "aligned"),
        "roi_align_backward_param": ("spatial_scale", "sampling_ratio", "aligned"),
        "roi_align_rotated_forward_param": ("spatial_scale", "sample_ratio", "aligned", "clockwise"),
        "roi_align_rotated_backward_param": ("spatial_scale", "sample_ratio", "aligned", "clockwise"),
        "deform_roi_pool_forward_param": ("spatial_scale", "sampling_ratio", "gamma"),
        "deform_roi_pool_backward_param": ("spatial_scale", "sampling_ratio", "gamma"),
        "roipoint_pool3d_param": ("num_sampled_points",),
        "roiaware_pool3d_forward_param": ("pool_method",),
        "roiaware_pool3d_backward_param": ("pool_method",),
        "voxelization_param": ("max_points", "max_voxels", "ndim", "deterministic"),
        "sync_batchnorm_gather_stats_with_counts_param": ("momentum", "eps"),
        "prior_box_param": ("im_height", "im_width", "step_h", "step_w", "offset", "clip", "min_max_aspect_ratios_order"),
        "box_iou_rotated_param": ("mode", "aligned"),
        "nms_rotated_param": ("iou_threshold",),
        "poly_nms_param": ("iou_threshold",),
        "nms_param": ("iou_threshold", "confidence_threshold", "max_output_boxes"),
        "yolo_box_param": ("class_num", "conf_thresh", "downsample_ratio", "clip_bbox", "scale_x_y", "iou_aware", "iou_aware_factor"),
        "fft_param": ("scale_factor", "direction"),
        "adamw_param": ("lr", "beta1", "beta2", "bias1", "bias2", "epsilon", "weight_decay", "scale"),
        "generate_proposals_v2_param": ("pre_nms_top_n", "post_nms_top_n", "nms_thresh", "min_size", "eta", "pixel_offset"),
        "logspace_param": ("start", "end", "base"),
        "bbox_overlaps_param": ("mode", "aligned", "offset"),
        "ball_query_param": ("min_radius", "max_radius", "nsample"),
        "masked_im2col_forward_param": ("kernel_h", "kernel_w", "pad_h", "pad_w"),
        "sync_batchnorm_stats_param": ("eps",),
        "psamask_forward_param": ("h_mask", "w_mask", "psa_type"),
        "psamask_backward_param": ("h_mask", "w_mask", "psa_type"),
        "roi_pooling_forward_param": ("spatial_scale",),
        "roi_pooling_backward_param": ("spatial_scale",),
        "psroipool_forward_param": ("spatial_scale", "group_size"),
        "psroipool_backward_param": ("spatial_scale",),
        "carafe_param": ("dimnb", "kernel_size", "group_size", "scale_factor"),
        "voxel_pooling_forward_param": ("num_voxel_z",),
        "focal_loss_sigmoid_forward_param": ("alpha", "gamma"),
        "focal_loss_sigmoid_backward_param": ("alpha", "gamma"),
        "moe_dispatch_forward_param": ("samples", "capacity", "hidden", "num_experts"),
        "moe_dispatch_backward_gate_param": ("samples", "capacity", "hidden", "num_experts"),
        "moe_dispatch_backward_data_param": ("samples", "capacity", "hidden", "num_experts"),
    }
    if "log_param" in groups and groups["log_param"]["log_base"] != "MLUOP_LOG_10":
        raise ValueError("Only log10 workloads are supported")
    return [float(groups[k][key]) for k, keys in values.items() if k in groups for key in keys]


def _fft_plan(n):
    """Pack the v1.8.1 R2C factor, twiddle and DFT tables for the six benchmark lengths."""
    import math
    import struct
    if n not in (8, 16, 32, 64, 128, 256):
        raise ValueError(f"Unsupported R2C length {n}")
    plan = bytearray(16384*4)
    radices = [n] if n <= 32 else [16, n//16]
    struct.pack_into("<10i", plan, 0, 1, n, 0, 0, 0, n, 1, 1, 1, 32)
    tw = []
    if len(radices) > 1:
        angles = [-math.tau*k*j/n for k in range(1, radices[1]) for j in range(9)]
        tw = [fn(x) for fn in (math.cos, math.sin) for x in angles]
        struct.pack_into(f"<{len(tw)}f", plan, 288*4, *tw)
    struct.pack_into("<4i", plan, 32*4, len(radices), 0, len(tw)*4, 1)
    stride = 1
    for i, radix in enumerate(radices):
        struct.pack_into("<4i", plan, (36+4*i)*4, radix, n//(radix*stride), stride, n//radix)
        stride *= radix
    table = 1344*4
    struct.pack_into("<18i", plan, table, *([-1]*18))
    offset = 9
    for i, radix in enumerate(dict.fromkeys(radices)):
        struct.pack_into("<ii", plan, table+8*i, radix, offset)
        width = (radix+15)//16*16
        for plane, fn in enumerate((math.cos, math.sin)):
            for k in range(radix):
                row = [fn(-math.tau*k*j/radix) for j in range(radix)]
                start = table+offset*8+(plane*radix+k)*width*4
                struct.pack_into(f"<{radix}f", plan, start, *row)
        offset += width*radix
    return plan


class Native:
    def __init__(self, library, case, stream):
        import torch
        self.lib = ct.CDLL(str(library))
        tensors = specs(case)
        shape = (I * 80)()
        for n, spec in enumerate(tensors):
            dims = spec["shape"]
            if len(dims) > 5 or spec["stride"] or len(tensors) > 10:
                raise ValueError("Unsupported tensor descriptor")
            data = [len(dims), TYPES.index(spec["dtype"]), LAYOUTS.index(spec["layout"]), *dims]
            shape[8*n:8*n+len(data)] = data
        self.shape = shape
        self.args = (F * 8)(*attributes(case))
        self.ctx = P()
        self.workspace = None
        self.fn = self.lib.case_launch if library.name == "official.so" else self.lib.bench_custom_launch
        self.fn.argtypes = [P, P, P, P, P, P]
        self.fn.restype = I
        if library.name == "official.so":
            size = ct.c_size_t()
            self.lib.case_create.argtypes = [ct.POINTER(P), I, P, P, P, ct.POINTER(ct.c_size_t)]
            self.lib.case_destroy.argtypes = [P]
            status = self.lib.case_create(ct.byref(self.ctx), len(tensors), shape, self.args, stream, ct.byref(size))
            if status:
                raise RuntimeError(f"Official setup failed: {status}")
            if size.value:
                try:
                    self.workspace = torch.empty(size.value, dtype=torch.uint8, device="mlu:0")
                except Exception:
                    self.close()
                    raise

        elif hasattr(self.lib, "bench_workspace_bytes"):
            # Allocate once per stream and case, outside graph replay and profiling.
            size_fn = self.lib.bench_workspace_bytes
            size_fn.argtypes = [ct.POINTER(I)]
            size_fn.restype = ct.c_size_t
            size = size_fn(shape)
            if size:
                self.workspace = torch.empty(size, dtype=torch.uint8, device="mlu:0")
                if case["operator"] == "fft":
                    plan = torch.frombuffer(_fft_plan(shape[4]), dtype=torch.uint8)
                    self.workspace.copy_(plan)

    def close(self):
        if self.ctx:
            self.lib.case_destroy(self.ctx)
            self.ctx = P()


_cache = {}


def native_for(root, library, case, stream):
    workspace = Path(os.environ.get("BENCH_WORKSPACE", root.parents[4]))
    path = workspace / "build/migration" / root.name / library
    # The single-stage R2C kernel reads the plan and writes directly to the
    # caller's output. Reuse it across warmup and graph capture streams so
    # capture never repeats the blocking CPU-to-MLU plan upload. The launch
    # still receives the current stream. Official handles remain queue-bound.
    shared_plan = root.name == "fft" and library == "custom.so"
    key = (path, case["case_id"], None if shared_plan else stream)
    if key not in _cache:
        _cache[key] = Native(path, case, stream)
    return _cache[key]


def dispatch(root, library, tensors, case_id):
    import torch
    import torch_mlu
    case = cases(root)[case_id]
    desc = specs(case)
    if len(tensors) != len(desc) or torch.mlu.current_device() != 0:
        raise ValueError("Expected the configured tensors on visible device 0")
    for x, spec in zip(tensors, desc):
        dtype = tensor_type(spec["dtype"])
        if (x.device != torch.device("mlu:0") or not x.is_contiguous()
                or list(x.shape) != spec["shape"] or x.dtype != dtype):
            raise ValueError(f"Invalid tensor for {case_id}: {spec['id']}")
    outputs = len(case["outputs"])
    for i in range(len(tensors)-outputs, len(tensors)):
        x = tensors[i]
        for y in tensors[:i]:
            if x.data_ptr() < y.data_ptr()+y.nbytes and y.data_ptr() < x.data_ptr()+x.nbytes:
                raise ValueError("Overlapping DPS output")
    stream = torch_mlu._MLUC._mlu_getCurrentRawStream(0)
    native = native_for(root, library, case, stream)
    bound = list(tensors)
    if library == "official.so" or root.name in {"adam_w", "moe_dispatch_forward",
                                                 "mutual_information_forward", "mutual_information_backward"}:
        # MLU-OPS updates these arguments in place. Do not mutate source tensors.
        copies = {"moe_dispatch_forward": [(5, 4)], "adam_w": [(5+i, i) for i in range(4)],
                  "mutual_information_forward": [(4, 3)], "mutual_information_backward": [(5, 4)]}
        for dst, src in copies.get(root.name, ()):
            bound[dst].copy_(bound[src])
        if root.name == "sync_batchnorm_gather_stats_with_counts":
            if not hasattr(native, "moving"):
                native.moving = [torch.empty_like(x) for x in tensors[3:5]]
            for i, buf in enumerate(native.moving, 3):
                bound[i] = buf.copy_(tensors[i])
    pointers = (P * len(bound))(*(x.data_ptr() for x in bound))
    scratch = native.workspace.data_ptr() if native.workspace is not None else None
    status = native.fn(native.ctx, pointers, native.shape, native.args, stream, scratch)
    if status:
        raise RuntimeError(f"{case_id} launch failed: {status}")
    return tensors[-1] if outputs == 1 else tensors[-outputs:]


@atexit.register
def release():
    for obj in _cache.values():
        obj.close()
    _cache.clear()
