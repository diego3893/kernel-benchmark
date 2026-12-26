import torch


def run(x, indices, weights, **kwargs):
    b, c, m = x.shape
    idx = indices.long().reshape(b, 1, -1).expand(-1, c, -1)
    values = x.gather(2, idx).reshape(b, c, -1, 3)
    return (values.float() * weights[:, None].float()).sum(-1).to(x.dtype)
