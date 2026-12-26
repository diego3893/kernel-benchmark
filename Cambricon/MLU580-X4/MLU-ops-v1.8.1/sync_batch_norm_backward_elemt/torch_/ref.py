import torch


def run(dy, x, mean, invstd, weight, dy_stat, dot_stat, **kwargs):
    shift = dy_stat + (x - mean) * invstd.square() * dot_stat
    return (dy - shift) * invstd * weight
