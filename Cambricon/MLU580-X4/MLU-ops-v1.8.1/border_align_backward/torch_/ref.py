import torch


def run(grad, boxes, indices, *, pool_size, output_shape, **kwargs):
    image = grad.new_zeros(output_shape, requires_grad=True)
    b, h, w, channels = image.shape
    a, z = boxes.chunk(2, dim=-1)
    delta = (z-a)/max(1, pool_size)
    t = torch.arange(pool_size+1, device=image.device)
    values = []
    with torch.enable_grad():
        for side, plane in enumerate(image.chunk(4, -1)):
            start, sign = (a, 1) if side < 2 else (z, -1)
            step = delta * delta.new_tensor([1-side%2, side%2]) * sign
            xy = start[:, :, None] + step[:, :, None]*t[:, None]
            ok = ((xy >= -1) & (xy <= xy.new_tensor([w, h]))).all(-1)
            grid = (2*xy+1)/xy.new_tensor([w, h])-1
            v = torch.nn.functional.grid_sample(plane.permute(0,3,1,2), grid,
                    padding_mode="border", align_corners=False)
            values.append(v.permute(0,2,3,1)*ok[..., None])
        samples = torch.stack(values, 2)
        selected = samples.gather(3, indices.long().unsqueeze(3)).squeeze(3)
        return torch.autograd.grad(selected, image, grad)[0]
