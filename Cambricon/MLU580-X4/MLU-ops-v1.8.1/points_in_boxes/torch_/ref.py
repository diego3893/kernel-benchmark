import torch


def run(points, boxes, **kwargs):
    dx, dy, dz = (points[:, :, None] - boxes[:, None, :, :3]).unbind(-1)
    w, h, depth, angle = boxes[:, None, :, 3:].unbind(-1)
    c, s = angle.cos(), angle.sin()
    inside = ((dx*c + dy*s).abs() < w/2 + 1e-5) & ((dy*c - dx*s).abs() < h/2 + 1e-5)
    inside &= dz.abs() <= depth/2
    return inside.int().argmax(-1).masked_fill(~inside.any(-1), -1).int()
