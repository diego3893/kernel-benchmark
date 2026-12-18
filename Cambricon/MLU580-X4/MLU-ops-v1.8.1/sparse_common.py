"""Tensor contracts and CNRT stream bridge; contains no operator implementation."""
import atexit
import ctypes
import os
from pathlib import Path
OPS = ("indice_convolution_forward", "indice_convolution_backward_data", "indice_convolution_backward_filter")

def dimensions(case, role):
    n = case["input_shapes"][2][2]
    ci = case["output_shapes"][0][-1] if role == 1 else case["input_shapes"][0][-1]
    co = case["input_shapes"][0][-1] if role == 1 else case["output_shapes"][0][-1]
    if role == 2: co = case["input_shapes"][1][-1]
    counts = list(map(int, next(iter(case["parameters"].values()))["indice_num"]))
    return n, ci, co, counts

class NativeBase:
    def __init__(self, library, case, role):
        self.lib = ctypes.CDLL(str(library))
        p = ctypes.c_void_p
        self.create = getattr(self.lib, self.prefix+"_create")
        self.invoke = getattr(self.lib, self.prefix+"_launch")
        self.destroy = getattr(self.lib, self.prefix+"_destroy")
        self.create.argtypes = [ctypes.POINTER(p), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        self.invoke.argtypes = [p, p, p, p, p, p]
        self.destroy.argtypes = [p]
        self.context = p()
        n, ci, co, counts = dimensions(case, role)
        if min(n, ci, co, len(counts))<=0 or any(c<=0 or c>n for c in counts): raise ValueError("Invalid sparse dimensions")
        self.counts = (ctypes.c_int64*len(counts))(*counts)
        self.check(self.create(ctypes.byref(self.context), n, ci, co, len(counts), self.counts))

    @staticmethod
    def check(status):
        if status: raise RuntimeError(f"Sparse native status {status}")

    def launch(self, tensors, output):
        import torch_mlu
        queue = torch_mlu._MLUC._mlu_getCurrentRawStream(0)
        self.check(self.invoke(self.context, *(t.data_ptr() for t in tensors), output.data_ptr(), queue))

    def close(self):
        if self.context:
            self.check(self.destroy(self.context)); self.context = None

_CACHE = {}
def adapter(cls, operator, a, b, pairs, counts, output):
    import torch
    if hasattr(counts, "device"):
        if counts.device.type != "cpu": raise ValueError("counts must be CPU metadata")
        counts = counts.tolist()
    if a.dtype!=torch.float32 or b.dtype!=torch.float32 or pairs.dtype!=torch.int32 or output.dtype!=torch.float32: raise ValueError("Expected fp32 and int32")
    if any(not t.is_contiguous() or t.device!=a.device or t.device.type!="mlu" for t in (a, b, pairs, output)): raise ValueError("Expected contiguous MLU tensors")
    if any(output.data_ptr()==t.data_ptr() for t in (a, b, pairs)): raise ValueError("Output must not alias inputs")
    case = {"input_shapes": [list(a.shape), list(b.shape), list(pairs.shape)], "output_shapes": [list(output.shape)], "parameters": {"param": {"indice_num": counts}}}
    role = OPS.index(operator.name)
    n, ci, co, counts = dimensions(case, role)
    offsets = len(counts)
    expected_a = (n, co if role==1 else ci)
    expected_b = (n, co) if role==2 else ((1, 1, offsets, ci, co) if role==0 else (1, offsets, ci, co))
    expected_out = (1, offsets, ci, co) if role==2 else (n, co if role==0 else ci)
    if tuple(a.shape)!=expected_a or tuple(b.shape)!=expected_b or tuple(pairs.shape)!=(offsets, 2, n) or tuple(output.shape)!=expected_out: raise ValueError("Sparse tensor shape mismatch")
    workspace = Path(os.environ.get("BENCH_WORKSPACE", operator.parents[4]))
    library = workspace/"build/migration"/operator.name/cls.filename
    key = (cls, str(library), str(a.device), tuple(a.shape), tuple(b.shape), tuple(output.shape), tuple(counts))
    if key not in _CACHE: _CACHE[key] = cls(library, case, role)
    _CACHE[key].launch([a, b, pairs], output)
    return output

@atexit.register
def release():
    for value in _CACHE.values(): value.close()
    _CACHE.clear()
