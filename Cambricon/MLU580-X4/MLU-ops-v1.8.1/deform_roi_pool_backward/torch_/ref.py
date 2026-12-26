import torch


def pool(image, rois, ph, pw, ratio, scale, aligned, rotated=False, clockwise=False, offsets=None, gamma=0):
    import math
    _, h, w, c = image.shape
    result = []
    for i, roi in enumerate(rois):
        batch = int(roi[0])
        x, y, rw, rh = (roi[1:5] * scale).tolist()
        if not rotated:
            rw, rh = rw-x, rh-y
        if not aligned:
            rw, rh = max(rw, 1.), max(rh, 1.)
        x, y = x-0.5*aligned, y-0.5*aligned
        nx = ratio or max(1, math.ceil(rw/pw))
        ny = ratio or max(1, math.ceil(rh/ph))
        ux = (torch.arange(pw*nx, device=image.device)+0.5)*rw/(pw*nx)
        uy = (torch.arange(ph*ny, device=image.device)+0.5)*rh/(ph*ny)
        yy, xx = torch.meshgrid(uy, ux, indexing="ij")
        if rotated:
            angle = float(roi[5]) * (-1 if clockwise else 1)
            cs, sn = math.cos(angle), math.sin(angle)
            xx, yy = xx-rw/2, yy-rh/2
            xx, yy = xx*cs+yy*sn, yy*cs-xx*sn
        if offsets is not None:
            dx, dy = offsets[i].repeat_interleave(ny, 1).repeat_interleave(nx, 2)
            xx, yy = xx+dx*gamma*rw, yy+dy*gamma*rh
        xx, yy = xx+x, yy+y
        ok = (xx >= -1) & (xx <= w) & (yy >= -1) & (yy <= h)
        # The upstream offset formula uses high-low, which vanishes when
        # either neighbor pair collapses. Keep image gradients at the edge.
        interior = (xx < w-1) & (yy < h-1)
        xx = torch.where(interior, xx, xx.detach())
        yy = torch.where(interior, yy, yy.detach())
        grid = torch.stack(((2*xx+1)/w-1, (2*yy+1)/h-1), -1)
        sampled = torch.nn.functional.grid_sample(image[batch:batch+1].permute(0,3,1,2),
                grid[None], padding_mode="border", align_corners=False)
        result.append((sampled[0].permute(1,2,0)*ok[..., None]).reshape(ph,ny,pw,nx,c).mean((1,3)))
    return torch.stack(result)


def run(grad, image, rois, offsets, *, output_shape, spatial_scale, sampling_ratio, gamma, **kwargs):
    _, ph, pw, _ = grad.shape
    with torch.enable_grad():
        image = grad.new_zeros(output_shape, requires_grad=True) + image.detach()
        offsets = offsets.detach().requires_grad_()
        y = pool(image, rois, ph, pw, sampling_ratio, spatial_scale, True, offsets=offsets, gamma=gamma)
        return torch.autograd.grad(y, (image, offsets), grad)
