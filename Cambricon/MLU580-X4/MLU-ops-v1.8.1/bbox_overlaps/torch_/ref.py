import torch


def run(left, right, *, mode, aligned, offset, **kwargs):
    if aligned:
        raise ValueError("Only pairwise cases are registered")
    l, r = left[:, None], right[None]
    wh = torch.minimum(l[..., 2:], r[..., 2:]) - torch.maximum(l[..., :2], r[..., :2])
    inter = (wh + offset).clamp_min(0).prod(-1)
    a = (l[..., 2:] - l[..., :2] + offset).prod(-1)
    b = (r[..., 2:] - r[..., :2] + offset).prod(-1)
    return inter / (a if mode else a+b-inter).clamp_min(offset)
