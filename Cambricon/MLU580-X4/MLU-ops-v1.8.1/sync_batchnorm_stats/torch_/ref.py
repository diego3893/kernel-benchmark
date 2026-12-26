import torch


def run(x, *, eps, **kwargs):
    var, mean = torch.var_mean(x, dim=(0, 1, 2), unbiased=False)
    return mean, torch.rsqrt(var + eps)
