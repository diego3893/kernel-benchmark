import torch


def run(grad, features, pooled, mapping, counts, used, **kwargs):
    result = torch.zeros_like(features)
    for i in range(int(used.item())):
        ids = (mapping == i).nonzero().flatten()
        if len(ids):
            equal = features[ids] == pooled[i]
            result[ids] = (equal & (equal.cumsum(0) == 1)) * grad[i]
    return result
