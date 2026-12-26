import torch


def run(x, boxes, *, spatial_scale, points, **kwargs):
    _, h, w, _ = x.shape
    # MLU-OPS stores each coordinate intermediate in the box dtype. Rounding
    # only after the bounds check can discard a valid edge sample.
    cy, cx, rw, rh, angle = boxes.unbind(-1)
    cx, cy = cx * spatial_scale, cy * spatial_scale
    samples = [(cx, cy)]
    if points == 5:
        cos = angle.float().cos().to(boxes.dtype)
        sin = angle.float().sin().to(boxes.dtype)
        u, v = rw * spatial_scale / 2, rh * spatial_scale / 2
        wx, wy = u * cos, u * sin
        hx, hy = -v * sin, v * cos
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            samples.append(((cx + sx * wx) + sy * hx, (cy + sx * wy) + sy * hy))
    src = x.float()
    out = src
    for xx, yy in samples:
        xx, yy = xx.float(), yy.float()
        ok = (xx >= -1) & (yy >= -1) & (xx <= w) & (yy <= h)
        grid = torch.stack(((2*xx+1)/w-1, (2*yy+1)/h-1), -1)
        v = torch.nn.functional.grid_sample(src.permute(0, 3, 1, 2), grid,
                                             padding_mode="border", align_corners=False)
        out = out + v.permute(0, 2, 3, 1) * ok[..., None]
    return out.to(x.dtype)
