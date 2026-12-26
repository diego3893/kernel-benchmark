import torch


def rows(ids, locations, capacity, num_experts):
    valid = (ids >= 0) & (ids < num_experts) & (locations >= 0) & (locations < capacity)
    return valid, ids[valid].long()*capacity + locations[valid].long()


def run(gates, ids, locations, x, dispatch, *, capacity, num_experts, **kwargs):
    out = dispatch.clone()
    valid, idx = rows(ids, locations, capacity, num_experts)
    for dst, src in zip(idx, gates[valid, None] * x[valid]):
        out[dst] = src
    return out
