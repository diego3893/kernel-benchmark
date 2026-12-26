import torch


def run(x, **kwargs):
    return torch.lgamma(x)
