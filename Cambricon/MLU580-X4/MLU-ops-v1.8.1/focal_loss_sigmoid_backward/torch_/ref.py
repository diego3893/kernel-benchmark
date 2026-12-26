import torch


def loss(x, target, alpha, gamma):
    pos = torch.arange(x.size(1), device=x.device) == target[:, None]
    z = torch.where(pos, x, -x)
    factor = torch.where(pos, alpha, 1.0-alpha)
    return factor * torch.sigmoid(-z).pow(gamma) * torch.nn.functional.softplus(-z)


def run(x, target, weight, *, alpha, gamma, **kwargs):
    with torch.enable_grad():
        logits = x.detach().requires_grad_()
        weights = torch.cat([weight, weight.new_ones(1)])[target.long()]
        total = (loss(logits, target, alpha, gamma) * weights[:, None]).sum()
        return torch.autograd.grad(total, logits)[0]
