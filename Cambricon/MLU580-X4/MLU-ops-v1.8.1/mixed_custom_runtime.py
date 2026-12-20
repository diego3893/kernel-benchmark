"""Dedicated custom mixed-kernel library loader."""
from mixed_common import adapter


class Kernel:
    prefix = "zcx_custom"
    filename = "custom.so"


def run(operator, *args):
    return adapter(Kernel, operator, *args)
