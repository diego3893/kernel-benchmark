import torch


def sample(image, grid):
    x = image.permute(0, 3, 1, 2).repeat_interleave(grid.shape[0] // image.shape[0], 0)
    values = torch.nn.functional.grid_sample(x, grid.flip(-1), align_corners=True)
    return values.permute(0, 2, 3, 1).contiguous()


def run(image, grid, **kwargs):
    return sample(image, grid)
