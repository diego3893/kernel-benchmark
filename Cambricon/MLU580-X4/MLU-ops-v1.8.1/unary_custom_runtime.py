"""Dedicated custom unary loader; no fallback to another implementation."""
import atexit
import ctypes
import os
from pathlib import Path
from unary_runtime import check, queue, validate

class CustomKernel:
    def __init__(self, library, count, dtype):
        self.count, self.dtype = count, dtype
        self.lib = ctypes.CDLL(str(library))
        self.lib.bench_custom_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                              ctypes.c_int, ctypes.c_void_p]
        self.lib.bench_custom_launch.restype = ctypes.c_int

    def launch(self, x, output):
        check(self.lib.bench_custom_launch(x.data_ptr(), output.data_ptr(), self.count, self.dtype, queue()))

    def close(self):
        pass


_CACHE = {}

def run(operator, x, output):
    dtype = validate(x, output)
    workspace = Path(os.environ.get("BENCH_WORKSPACE", operator.parents[4]))
    library = workspace / "build/migration" / operator.name / "custom.so"
    key = (str(library.resolve()), str(x.device), x.numel(), dtype)
    if key not in _CACHE:
        _CACHE[key] = CustomKernel(library, x.numel(), dtype)
    _CACHE[key].launch(x, output)
    return output

@atexit.register
def release():
    for entry in _CACHE.values():
        entry.close()
    _CACHE.clear()
