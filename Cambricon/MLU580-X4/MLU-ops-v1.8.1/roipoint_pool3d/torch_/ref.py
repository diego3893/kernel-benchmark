import torch


def local_points(points, box):
    dx, dy, z = (points - box[:3]).unbind(1)
    c, s = box[6].cos(), box[6].sin()
    x, y = dx*c + dy*s, dy*c - dx*s
    ok = (x.abs() < box[3]/2) & (y.abs() < box[4]/2) & (z >= 0) & (z <= box[5])
    return ok, torch.stack((x+box[3]/2, y+box[4]/2, z), 1)


def run(points, features, boxes, *, num_sampled_points, output_shape, **kwargs):
    data = torch.cat((points, features), -1)
    out = data.new_zeros(output_shape)
    empty = torch.ones(boxes.shape[:2], dtype=torch.int32)
    for b, group in enumerate(boxes):
        for i, box in enumerate(group):
            valid, _ = local_points(points[b], box)
            selected = data[b, valid]
            if len(selected):
                out[b, i] = selected[torch.arange(num_sampled_points) % len(selected)]
                empty[b, i] = 0
    return out, empty
