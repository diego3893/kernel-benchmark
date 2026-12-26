import torch


def run(indices, arg, grad, *, pool_method, output_shape, **kwargs):
    out = grad.new_zeros(output_shape)
    c = output_shape[-1]
    if not pool_method:
        idx = arg.reshape(-1, c).long()
        return out.scatter_add_(0, idx.clamp_min(0), grad.reshape(-1, c).masked_fill(idx < 0, 0))
    for row, g in zip(indices.flatten(0, -2), grad.reshape(-1, c)):
        count = int(row[0])
        if count:
            out.index_add_(0, row[1:count+1].long(), (g/count).expand(count, c))
    return out
