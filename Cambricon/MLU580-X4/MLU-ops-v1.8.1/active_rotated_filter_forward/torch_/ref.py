import torch


def run(filters, indices, *, output_shape, **kwargs):
    out_planes, in_planes = filters.shape[:2]
    rotations = indices.shape[-1]
    src = filters.flatten(2).unsqueeze(1).expand(-1, rotations, -1, -1)
    dst = indices.reshape(-1, rotations).T.long() - 1
    out = filters.new_empty(src.shape)
    out.scatter_(3, dst[None, :, None, :].expand_as(src), src)
    return out.reshape(output_shape)
