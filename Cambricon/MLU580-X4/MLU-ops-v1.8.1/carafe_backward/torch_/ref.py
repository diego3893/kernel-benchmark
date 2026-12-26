import torch


def upsample(image, mask, kernel_size, scale_factor):
    b, h, w, c = image.shape
    patches = torch.nn.functional.unfold(image.permute(0, 3, 1, 2), kernel_size, padding=kernel_size//2)
    patches = patches.reshape(b, c, kernel_size**2, h, w).permute(0, 3, 4, 1, 2)
    patches = patches.repeat_interleave(scale_factor, 1).repeat_interleave(scale_factor, 2)
    return (patches * mask.unsqueeze(-2)).sum(-1)


def run(image, mask, grad, *, kernel_size, scale_factor, **kwargs):
    with torch.enable_grad():
        x = image.detach().requires_grad_()
        weights = mask.detach().requires_grad_()
        y = upsample(x, weights, kernel_size, scale_factor)
        return torch.autograd.grad(y, (x, weights), grad)
