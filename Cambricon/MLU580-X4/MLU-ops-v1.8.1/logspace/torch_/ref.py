import torch


def run(*, start, end, steps, base, **kwargs):
    return torch.logspace(start, end, int(steps), base=base, dtype=torch.float32)
