import torch


def run(x, means, inv, moving_mean, moving_var, counts, **kwargs):
    weight = counts.double().reshape(-1, 1)
    weight = weight / weight.sum()
    mean = (means * weight).sum(0)
    variance = (weight * (inv.double().reciprocal().square() + (means-mean).square())).sum(0)
    return mean.float(), variance.rsqrt().float()
