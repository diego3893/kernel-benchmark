import torch


def run(unknown, known, **kwargs):
    d = (unknown[:, :, None] - known[:, None]).square().sum(-1)
    dist, idx = torch.sort(d, dim=-1, stable=True)
    return dist[..., :3].contiguous(), idx[..., :3].int().contiguous()
