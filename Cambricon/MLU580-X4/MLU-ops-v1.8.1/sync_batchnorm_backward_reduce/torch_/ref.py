import torch


def run(dy, x, mean, invstd, weight, **kwargs):
    total = dy.sum((0, 1, 2))
    dot = (dy * (x - mean)).sum((0, 1, 2))
    return total, dot, dot * invstd, total.clone()
