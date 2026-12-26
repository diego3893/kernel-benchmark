import torch


def run(centers, points, *, min_radius, max_radius, nsample, **kwargs):
    d = (centers[:, :, None] - points[:, None]).square().sum(-1)
    valid = (d == 0) | ((d >= min_radius**2) & (d < max_radius**2))
    n = points.size(1)
    ids = torch.arange(n, device=d.device).expand_as(d).masked_fill(~valid, n)
    ids = torch.nn.functional.pad(ids, (0, max(0, nsample-n)), value=n)
    ids = ids.sort().values[..., :nsample]
    first = ids[..., :1].masked_fill(ids[..., :1] == n, 0)
    return torch.where(ids == n, first, ids).int()
