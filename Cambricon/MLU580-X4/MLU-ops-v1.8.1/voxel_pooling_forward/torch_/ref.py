import torch


def run(xyz, features, *, num_voxel_x, num_voxel_y, num_voxel_z, output_shape, **kwargs):
    x, y, z = xyz.long().unbind(-1)
    valid = ((x >= 0) & (x < num_voxel_x) & (y >= 0) & (y < num_voxel_y)
             & (z >= 0) & (z < num_voxel_z))
    b = torch.arange(x.size(0), device=x.device)[:, None].expand_as(x)
    memo = torch.stack((b, y, x), -1).masked_fill(~valid[..., None], -1).int()
    output = features.new_zeros(output_shape)
    output.index_put_((b[valid], y[valid], x[valid]), features[valid], accumulate=True)
    return output, memo
