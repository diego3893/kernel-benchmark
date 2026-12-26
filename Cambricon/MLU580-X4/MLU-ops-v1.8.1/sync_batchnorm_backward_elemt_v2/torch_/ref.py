import torch


def run(dy, x, mean, invstd, weight, dy_stat, dot_stat, count, **kwargs):
    shift = dy_stat + (x - mean) * invstd.square() * dot_stat
    return (dy - shift / count.sum()) * invstd * weight
