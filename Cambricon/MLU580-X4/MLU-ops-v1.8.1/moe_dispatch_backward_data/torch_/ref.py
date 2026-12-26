import torch


def rows(ids, locations, capacity, num_experts):
    valid = (ids >= 0) & (ids < num_experts) & (locations >= 0) & (locations < capacity)
    return valid, ids[valid].long()*capacity + locations[valid].long()


def run(gates, ids, locations, dispatch, *, capacity, num_experts, output_shape, **kwargs):
    out = gates.new_zeros(output_shape)
    valid, idx = rows(ids, locations, capacity, num_experts)
    out[valid] = gates[valid, None] * dispatch[idx]
    return out
