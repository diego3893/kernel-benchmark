import torch


def rows(ids, locations, capacity, num_experts):
    valid = (ids >= 0) & (ids < num_experts) & (locations >= 0) & (locations < capacity)
    return valid, ids[valid].long()*capacity + locations[valid].long()


def run(ids, locations, x, dispatch, *, capacity, num_experts, output_shape, **kwargs):
    out = x.new_zeros(output_shape)
    valid, idx = rows(ids, locations, capacity, num_experts)
    out[valid] = (x[valid] * dispatch[idx]).sum(-1)
    return out
