"""Tensor contracts and CNRT stream bridge for mixed DCN/MSDA operators."""
import atexit
import ctypes
import os
from pathlib import Path

OPS = (
    "dcn_forward",
    "dcn_backward_data",
    "dcn_backward_weight",
    "ms_deform_attn_forward",
    "ms_deform_attn_backward",
)
DCN_OPS = OPS[:3]
MSDA_OPS = OPS[3:]


def _dcn_defaults():
    return {
        "dimnb": 4,
        "pad": [1, 1, 1, 1],
        "stride": [1, 1],
        "dilation": [1, 1],
        "deformable_group": 1,
        "conv_group": 1,
        "im2col_step": 1,
        "compute_type": "DTYPE_FLOAT",
    }


def dcn_dims(case, role):
    params = next(iter(case.get("parameters", {}).values()), None) if case.get("parameters") else None
    if params is None:
        params = _dcn_defaults()
    elif "dcn_param" in case.get("parameters", {}):
        params = case["parameters"]["dcn_param"]
    shapes = case["input_shapes"]
    n, hi, wi, ci = map(int, shapes[0])
    _, ho, wo, offset_channels = map(int, shapes[1])
    if role == 0:
        mask_channels = int(shapes[2][3])
        co, kh, kw, ci_pg = map(int, shapes[3])
        grad_out = int(shapes[4][0])
        use_mask, use_bias = 1, 1
        if grad_out != co or ci_pg * int(params["conv_group"]) != ci:
            raise ValueError("Invalid DCN forward shapes")
    elif role == 1:
        co, kh, kw, ci_pg = map(int, shapes[2])
        if list(shapes[3]) != [n, ho, wo, co]:
            raise ValueError("Invalid DCN backward_data grad_output shape")
        mask_channels = int(params["deformable_group"]) * kh * kw
        use_mask, use_bias = 0, 0
    else:
        mask_channels = int(shapes[2][3])
        co, kh, kw, ci_pg = map(int, case["output_shapes"][0])
        if list(shapes[3]) != [n, ho, wo, co]:
            raise ValueError("Invalid DCN backward_weight grad_output shape")
        use_mask, use_bias = 1, 1
    dg = int(params["deformable_group"])
    g = int(params["conv_group"])
    pad = list(map(int, params["pad"]))
    stride = list(map(int, params["stride"]))
    dilation = list(map(int, params["dilation"]))
    if len(pad) != 4 or len(stride) != 2 or len(dilation) != 2:
        raise ValueError("Invalid DCN parameter length")
    if offset_channels != dg * kh * kw * 2:
        raise ValueError("Offset channel count does not match deformable groups")
    if mask_channels != dg * kh * kw:
        raise ValueError("Mask channel count does not match deformable groups")
    if ci % g or co % g or ci_pg != ci // g or co % g:
        raise ValueError("Invalid DCN group channels")
    return {
        "N": n, "hi": hi, "wi": wi, "ci": ci,
        "ho": ho, "wo": wo, "co": co, "kh": kh, "kw": kw,
        "pad_h": pad[0], "pad_w": pad[2] if len(pad) == 4 else pad[1],
        "stride_h": stride[0], "stride_w": stride[1],
        "dil_h": dilation[0], "dil_w": dilation[1],
        "dg": dg, "g": g, "im2col_step": int(params["im2col_step"]),
        "use_mask": use_mask, "use_bias": use_bias,
        "ci_pg": ci_pg, "co_pg": co // g, "M": n * ho * wo,
        "K": kh * kw * ci_pg, "offset_channels": offset_channels,
        "mask_channels": mask_channels,
    }


def msda_dims(case, role):
    shapes = case["input_shapes"]
    b, num_keys, heads, channels = map(int, shapes[0])
    levels, two = map(int, shapes[1])
    if two != 2 or int(shapes[2][0]) != levels:
        raise ValueError("Invalid MSDA spatial metadata shape")
    q, h2, l2, points, two2 = map(int, shapes[3][1:])
    if tuple(shapes[3]) != (b, q, heads, levels, points, 2):
        raise ValueError("Invalid MSDA sampling_loc shape")
    if tuple(shapes[4]) != (b, q, heads, levels, points):
        raise ValueError("Invalid MSDA attn_weight shape")
    params = case.get("parameters", {})
    if params:
        key = "ms_deform_attn_forward_param" if role == 0 else "ms_deform_attn_backward_param"
        im2col_step = int(next(iter(params.values())).get("im2col_step", 1)) if key not in params else int(params[key]["im2col_step"])
    else:
        im2col_step = int(case.get("im2col_step", 1))
    if role == 1:
        if tuple(shapes[5]) != (b, q, heads, channels):
            raise ValueError("Invalid MSDA grad_output shape")
        if list(map(int, case["output_shapes"][0])) != [b, num_keys, heads, channels]:
            raise ValueError("Invalid MSDA grad_value shape")
        if list(map(int, case["output_shapes"][1])) != [b, q, heads, levels, points, 2]:
            raise ValueError("Invalid MSDA grad_sampling_loc shape")
        if list(map(int, case["output_shapes"][2])) != [b, q, heads, levels, points]:
            raise ValueError("Invalid MSDA grad_attn_weight shape")
    elif list(map(int, case["output_shapes"][0])) != [b, q, heads, channels]:
        raise ValueError("Invalid MSDA output shape")
    if min(b, num_keys, heads, channels, levels, q, points) <= 0 or im2col_step <= 0:
        raise ValueError("Invalid MSDA dimensions")
    return {
        "B": b, "S": num_keys, "H": heads, "C": channels,
        "L": levels, "Q": q, "P": points, "im2col_step": im2col_step,
    }


def dimensions(case, role):
    return dcn_dims(case, role) if role < 3 else msda_dims(case, role - 3)


def _tensor_shapes(operator, args, role):
    if operator.name in DCN_OPS:
        if len(args) != 6:
            raise ValueError("Unexpected DCN argument count")
        in_count = 5 if role == 0 else 4
        return [list(t.shape) for t in args[:in_count]], [list(t.shape) for t in args[in_count:]]
    forward = operator.name == "ms_deform_attn_forward"
    in_count = 5 if forward else 6
    if len(args) != in_count + (1 if forward else 3):
        raise ValueError("Unexpected MSDA argument count")
    return [list(t.shape) for t in args[:in_count]], [list(t.shape) for t in args[in_count:]]


def _validate(operator, role, args):
    import torch
    if not args:
        raise ValueError("Missing tensors")
    device = args[0].device
    if device.type != "mlu":
        raise ValueError("Expected MLU tensors")
    input_shapes, output_shapes = _tensor_shapes(operator, args, role)
    if operator.name in DCN_OPS:
        if any(t.dtype != torch.float32 for t in args):
            raise ValueError("Expected fp32 DCN tensors")
    else:
        int_indices = (1, 2)
        for index, tensor in enumerate(args[:len(args) - len(output_shapes)]):
            expected = torch.int32 if index in int_indices else torch.float32
            if tensor.dtype != expected:
                raise ValueError("Unexpected MSDA input dtype")
        if any(t.dtype != torch.float32 for t in args[len(args) - len(output_shapes):]):
            raise ValueError("Expected fp32 MSDA outputs")
    if any(not t.is_contiguous() or t.device != device for t in args):
        raise ValueError("Expected contiguous tensors on one MLU device")
    in_count = len(args) - len(output_shapes)
    outputs = args[in_count:]
    ptrs = [t.data_ptr() for t in args]
    if len(set(ptrs)) != len(ptrs):
        raise ValueError("Output must not alias inputs or other outputs")
    case = {"input_shapes": input_shapes, "output_shapes": output_shapes}
    dims = dimensions(case, role)
    if operator.name in DCN_OPS:
        if role == 0:
            expected = [[dims["N"], dims["hi"], dims["wi"], dims["ci"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["offset_channels"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["mask_channels"]],
                        [dims["co"], dims["kh"], dims["kw"], dims["ci_pg"]],
                        [dims["co"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["co"]]]
        elif role == 1:
            expected = [[dims["N"], dims["hi"], dims["wi"], dims["ci"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["offset_channels"]],
                        [dims["co"], dims["kh"], dims["kw"], dims["ci_pg"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["co"]],
                        [dims["N"], dims["hi"], dims["wi"], dims["ci"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["offset_channels"]]]
        else:
            expected = [[dims["N"], dims["hi"], dims["wi"], dims["ci"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["offset_channels"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["mask_channels"]],
                        [dims["N"], dims["ho"], dims["wo"], dims["co"]],
                        [dims["co"], dims["kh"], dims["kw"], dims["ci_pg"]],
                        [dims["co"]]]
        if input_shapes + output_shapes != expected:
            raise ValueError("DCN tensor shape mismatch")
    else:
        base = [[dims["B"], dims["S"], dims["H"], dims["C"]],
                [dims["L"], 2], [dims["L"]],
                [dims["B"], dims["Q"], dims["H"], dims["L"], dims["P"], 2],
                [dims["B"], dims["Q"], dims["H"], dims["L"], dims["P"]]]
        if operator.name == "ms_deform_attn_forward":
            expected = base + [[dims["B"], dims["Q"], dims["H"], dims["C"]]]
        else:
            expected = base + [
                [dims["B"], dims["Q"], dims["H"], dims["C"]],
                [dims["B"], dims["S"], dims["H"], dims["C"]],
                [dims["B"], dims["Q"], dims["H"], dims["L"], dims["P"], 2],
                [dims["B"], dims["Q"], dims["H"], dims["L"], dims["P"]],
            ]
        if input_shapes + output_shapes != expected:
            raise ValueError("MSDA tensor shape mismatch")
    return case, dims


class DcnNative:
    prefix = ""
    filename = ""

    def __init__(self, library, case, role):
        self.role = role
        self.lib = ctypes.CDLL(str(library))
        p = ctypes.c_void_p
        self.create = getattr(self.lib, self.prefix + "_create")
        self.invoke = getattr(self.lib, self.prefix + "_launch")
        self.destroy = getattr(self.lib, self.prefix + "_destroy")
        self.create.argtypes = [ctypes.POINTER(p)] + [ctypes.c_int] * 20
        self.invoke.argtypes = [p] * 8
        self.destroy.argtypes = [p]
        self.context = p()
        d = dcn_dims(case, role)
        self.use_mask = 1 if role in (0, 2) else 0
        self.use_bias = 1 if role in (0, 2) else 0
        status = self.create(
            ctypes.byref(self.context), d["N"], d["hi"], d["wi"], d["ci"],
            d["ho"], d["wo"], d["co"], d["kh"], d["kw"],
            d["pad_h"], d["pad_w"], d["stride_h"], d["stride_w"],
            d["dil_h"], d["dil_w"], d["dg"], d["g"], d["im2col_step"],
            self.use_mask, self.use_bias,
        )
        self.check(status)

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"Mixed native status {status}")

    def launch(self, tensors, outputs):
        import torch_mlu
        queue = torch_mlu._MLUC._mlu_getCurrentRawStream(0)
        if self.role == 0:
            payload = [tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], outputs[0]]
        elif self.role == 1:
            payload = [tensors[0], tensors[1], tensors[2], tensors[3], outputs[0], outputs[1]]
        else:
            payload = [tensors[0], tensors[1], tensors[2], tensors[3], outputs[0], outputs[1]]
        self.check(self.invoke(self.context, *(t.data_ptr() for t in payload), queue))

    def close(self):
        if self.context:
            self.check(self.destroy(self.context))
            self.context = None


class MsdaNative:
    prefix = ""
    filename = ""

    def __init__(self, library, case, role):
        self.role = role
        self.lib = ctypes.CDLL(str(library))
        p = ctypes.c_void_p
        self.create = getattr(self.lib, self.prefix + "_create")
        self.invoke = getattr(self.lib, self.prefix + "_launch")
        self.destroy = getattr(self.lib, self.prefix + "_destroy")
        self.create.argtypes = [ctypes.POINTER(p)] + [ctypes.c_int] * 8
        self.invoke.argtypes = [p] * 11
        self.destroy.argtypes = [p]
        self.context = p()
        d = msda_dims(case, role)
        self.check(self.create(
            ctypes.byref(self.context), d["B"], d["S"], d["H"], d["C"],
            d["L"], d["Q"], d["P"], d["im2col_step"],
        ))

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"Mixed native status {status}")

    def launch(self, tensors, outputs):
        import torch_mlu
        queue = torch_mlu._MLUC._mlu_getCurrentRawStream(0)
        if self.role == 0:
            payload = [tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], None,
                       outputs[0], None, None, queue]
        else:
            payload = [tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5],
                       outputs[0], outputs[1], outputs[2], queue]
        self.check(self.invoke(self.context, *(t.data_ptr() if hasattr(t, "data_ptr") else t for t in payload)))

    def close(self):
        if self.context:
            self.check(self.destroy(self.context))
            self.context = None


_CACHE = {}


def adapter(cls, operator, *args):
    role = OPS.index(operator.name)
    case, dims = _validate(operator, role, args)
    outputs = args[-1:] if (operator.name in ("dcn_forward", "ms_deform_attn_forward")) else (
        args[-2:] if operator.name in ("dcn_backward_data", "dcn_backward_weight") else args[-3:]
    )
    inputs = args[:-len(outputs)]
    workspace = Path(os.environ.get("BENCH_WORKSPACE", operator.parents[4]))
    library = workspace / "build/migration" / operator.name / cls.filename
    key = (cls, str(library), str(args[0].device), role,
           tuple(tuple(t.shape) for t in inputs), tuple(tuple(t.shape) for t in outputs),
           tuple(str(t.dtype) for t in args))
    if key not in _CACHE:
        native_cls = DcnNative if operator.name in DCN_OPS else MsdaNative
        native_role = role if operator.name in DCN_OPS else role - 3
        class Bound(native_cls):
            prefix = cls.prefix
            filename = cls.filename
        _CACHE[key] = Bound(library, case, native_role)
    _CACHE[key].launch(inputs, outputs)
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


@atexit.register
def release():
    for value in _CACHE.values():
        value.close()
    _CACHE.clear()
