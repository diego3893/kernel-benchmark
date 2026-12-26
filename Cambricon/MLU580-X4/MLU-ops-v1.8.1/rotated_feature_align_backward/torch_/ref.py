import torch


def run(x, boxes, *, spatial_scale, points, **kwargs):
    b, h, w, c = x.shape
    y, z, rw, rh, angle = boxes.float().unbind(-1)
    with torch.enable_grad():
        src = torch.zeros_like(x, requires_grad=True)
        out = src
        for sx, sy in [(0,0), (1,1), (-1,1), (-1,-1), (1,-1)][:points]:
            xx = (z + (sx*rw*angle.cos()-sy*rh*angle.sin())/2)*spatial_scale
            yy = (y + (sx*rw*angle.sin()+sy*rh*angle.cos())/2)*spatial_scale
            ok = (xx >= -1) & (yy >= -1) & (xx <= w) & (yy <= h)
            grid = torch.stack(((2*xx+1)/w-1, (2*yy+1)/h-1), -1)
            v = torch.nn.functional.grid_sample(src.permute(0,3,1,2), grid, padding_mode="border", align_corners=False)
            out = out + v.permute(0,2,3,1)*ok[..., None]
        return torch.autograd.grad(out, src, x)[0]
