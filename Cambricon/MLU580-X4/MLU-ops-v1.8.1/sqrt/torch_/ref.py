"""Mathematical reference; output allocation can be excluded through DPS."""
import torch


def run(x, output=None):
    return torch.sqrt(x, out=output)
