import torch


def sample(image, grid):
    x = image.permute(0, 3, 1, 2).repeat_interleave(grid.shape[0] // image.shape[0], 0)
    values = torch.nn.functional.grid_sample(x, grid.flip(-1), align_corners=True)
    return values.permute(0, 2, 3, 1).contiguous()


def run(grad, grid, *, output_shape, **kwargs):
    with torch.enable_grad():
        image = grad.new_zeros(output_shape, requires_grad=True)
        return torch.autograd.grad(sample(image, grid), image, grad)[0].contiguous()
