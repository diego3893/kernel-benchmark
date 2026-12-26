import torch


def run(image, rois, *, spatial_scale, output_shape, **kwargs):
    import math
    n, ph, pw, channels = output_shape
    _, h, w, _ = image.shape
    out = image.new_zeros(output_shape)
    idx = torch.full(output_shape, -1, dtype=torch.int32, device=image.device)
    for i, roi in enumerate(rois):
        coords = roi[1:] * spatial_scale
        l, t, r, b = (coords.sign() * (coords.abs()+0.5).floor()).int().tolist()
        bh, bw = max(1, b-t+1)/ph, max(1, r-l+1)/pw
        for y in range(ph):
            for x in range(pw):
                y0, y1 = max(0, t+math.floor(y*bh)), min(h, t+math.ceil((y+1)*bh))
                x0, x1 = max(0, l+math.floor(x*bw)), min(w, l+math.ceil((x+1)*bw))
                if y1 > y0 and x1 > x0:
                    patch = image[int(roi[0]), y0:y1, x0:x1].reshape(-1, channels)
                    values, pos = patch.max(0)
                    out[i, y, x] = values
                    idx[i, y, x] = (pos//(x1-x0)+y0)*w + pos%(x1-x0)+x0
    return out, idx
