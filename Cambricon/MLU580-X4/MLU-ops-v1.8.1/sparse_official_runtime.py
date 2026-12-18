"""Dedicated official sparse library loader."""
from pathlib import Path
from sparse_common import NativeBase, adapter

class Kernel(NativeBase):
    prefix = "zcx_official"
    filename = "official.so"


def run(operator, a, b, pairs, counts, output):
    return adapter(Kernel, operator, a, b, pairs, counts, output)
