import torch


def run(image, rois, *, spatial_scale, pooled_height, pooled_width, output_dim, output_shape, **kwargs):
    import math
    _, h, w, _ = image.shape
    result = image.new_zeros(output_shape)
    mapping = torch.empty_like(result, dtype=torch.int32)
    for r, roi in enumerate(rois):
        v = roi[1:]
        left, top, right, bottom = (v.sign() * (v.abs()+0.5).floor() * spatial_scale).tolist()
        bw = max(0.1, right+spatial_scale-left)/pooled_width
        bh = max(0.1, bottom+spatial_scale-top)/pooled_height
        for y in range(pooled_height):
            for x in range(pooled_width):
                l, t = max(0, math.floor(left+x*bw)), max(0, math.floor(top+y*bh))
                end_x = min(w, math.ceil(left+(x+1)*bw))
                end_y = min(h, math.ceil(top+(y+1)*bh))
                for k in range(output_dim):
                    ch = (k*pooled_height+y)*pooled_width+x
                    mapping[r, y, x, k] = ch
                    if end_x > l and end_y > t:
                        result[r, y, x, k] = image[int(roi[0]), t:end_y, l:end_x, ch].mean()
    return result, mapping
