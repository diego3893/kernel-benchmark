import torch


def run(points, size, bounds, *, max_points, max_voxels, output_shape, **kwargs):
    coords = ((points[:, :3] - bounds[:3])/size).floor().int()
    grid = ((bounds[3:]-bounds[:3])/size + 0.5).floor()
    voxels = points.new_zeros(output_shape)
    keys = coords.new_zeros((max_voxels, 3))
    counts = coords.new_zeros(max_voxels)
    rows = {}
    for i in ((coords >= 0) & (coords < grid)).all(1).nonzero().flatten():
        key = tuple(coords[i].flip(0).tolist())
        if key not in rows and len(rows) == max_voxels:
            continue
        row = rows.setdefault(key, len(rows))
        if counts[row] < max_points:
            keys[row] = coords[i].flip(0)
            voxels[row, int(counts[row])] = points[i]
            counts[row] += 1
    return voxels, keys, counts, counts.new_tensor([len(rows)])
