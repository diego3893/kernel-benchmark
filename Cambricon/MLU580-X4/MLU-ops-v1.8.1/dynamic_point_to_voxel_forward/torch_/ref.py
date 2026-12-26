import torch


def run(features, coords, **kwargs):
    valid = (coords >= 0).all(1)
    unique, inverse, counts = torch.unique(coords[valid], dim=0, sorted=True,
                                            return_inverse=True, return_counts=True)
    m = len(unique)
    data, positions = torch.zeros_like(features), torch.zeros_like(coords)
    ids = coords.new_full((len(coords),), -1)
    size = torch.zeros_like(ids)
    positions[:m], ids[valid], size[:m] = unique, inverse.int(), counts.int()
    data.index_add_(0, inverse, features[valid])
    data[:m] /= counts[:, None]
    return data, positions, ids, size, ids.new_tensor([m])
