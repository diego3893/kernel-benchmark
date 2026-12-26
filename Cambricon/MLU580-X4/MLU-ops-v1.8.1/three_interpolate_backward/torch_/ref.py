import torch


def run(grad, indices, weights, *, output_shape, **kwargs):
    b, c, n = grad.shape
    out = torch.zeros(output_shape, dtype=torch.float32, device=grad.device)
    idx = indices.long().reshape(b, 1, -1).expand(-1, c, -1)
    src = grad.float().unsqueeze(-1) * weights[:, None].float()
    return out.scatter_add_(2, idx, src.flatten(2)).to(grad.dtype)
