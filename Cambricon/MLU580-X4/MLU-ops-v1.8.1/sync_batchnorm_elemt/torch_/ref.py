import torch


def run(x, mean, invstd, weight, bias, **kwargs):
    return (x - mean) * invstd * weight + bias
