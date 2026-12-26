"""Dedicated official unary loader; no fallback to another implementation."""
import atexit
import ctypes
import os
from pathlib import Path
from unary_runtime import check, queue, validate

class OfficialKernel:
    def __init__(self, library, count, dtype):
        self.lib = ctypes.CDLL(str(library))
        ptr = ctypes.c_void_p
        self.lib.bench_official_create.argtypes = [ctypes.POINTER(ptr), ctypes.c_int, ctypes.c_int]
        self.lib.bench_official_create.restype = ctypes.c_int
        self.lib.bench_official_launch.argtypes = [ptr, ptr, ptr, ptr]
        self.lib.bench_official_launch.restype = ctypes.c_int
        self.lib.bench_official_destroy.argtypes = [ptr]
        self.lib.bench_official_destroy.restype = ctypes.c_int
        self.context = ptr()
        check(self.lib.bench_official_create(ctypes.byref(self.context), count, dtype))

    def launch(self, x, output):
        check(self.lib.bench_official_launch(self.context, x.data_ptr(), output.data_ptr(), queue()))

    def close(self):
        if self.context:
            check(self.lib.bench_official_destroy(self.context))
            self.context = ctypes.c_void_p()


_CACHE = {}

def run(operator, x, output):
    dtype = validate(x, output)
    workspace = Path(os.environ.get("BENCH_WORKSPACE", operator.parents[4]))
    library = workspace / "build/migration" / operator.name / "official.so"
    key = (str(library.resolve()), str(x.device), x.numel(), dtype)
    if key not in _CACHE:
        _CACHE[key] = OfficialKernel(library, x.numel(), dtype)
    _CACHE[key].launch(x, output)
    return output

@atexit.register
def release():
    for entry in _CACHE.values():
        entry.close()
    _CACHE.clear()
