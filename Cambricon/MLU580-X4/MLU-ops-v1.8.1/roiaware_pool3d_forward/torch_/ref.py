import torch


def local_points(points, box):
    dx, dy, z = (points - box[:3]).unbind(1)
    c, s = box[6].cos(), box[6].sin()
    x, y = dx*c + dy*s, dy*c - dx*s
    ok = (x.abs() < box[3]/2) & (y.abs() < box[4]/2) & (z >= 0) & (z <= box[5])
    return ok, torch.stack((x+box[3]/2, y+box[4]/2, z), 1)


def run(boxes, points, features, *, output_shape, max_pts_each_voxel, pool_method, **kwargs):
    indices = torch.zeros((*output_shape[:-1], max_pts_each_voxel), dtype=torch.int32)
    arg = torch.full(output_shape, 0 if pool_method else -1, dtype=torch.int32)
    out = features.new_zeros(output_shape)
    dims = torch.tensor(output_shape[1:4])
    for i, box in enumerate(boxes):
        valid, local = local_points(points, box)
        cells = (local / (box[3:6]/dims)).long().clamp_min(0).minimum(dims-1)
        for j in valid.nonzero().flatten():
            row = indices[(i, *cells[j].tolist())]
            if row[0] < max_pts_each_voxel-1:
                row[0] += 1
                row[int(row[0])] = j
    for key in (indices[..., 0] > 0).nonzero().tolist():
        key = tuple(key)
        row = indices[key]
        ids = row[1:1+int(row[0])].long()
        if pool_method:
            out[key] = features[ids].mean(0)
        else:
            values, where = features[ids].max(0)
            out[key], arg[key] = values, ids[where].int()
    return arg, indices, out
