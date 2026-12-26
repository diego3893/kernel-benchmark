"""Dedicated official mixed-operator library loader."""
from mixed_common import adapter


class Kernel:
    prefix = "bench_official"
    filename = "official.so"


def run(operator, *args):
    return adapter(Kernel, operator, *args)
