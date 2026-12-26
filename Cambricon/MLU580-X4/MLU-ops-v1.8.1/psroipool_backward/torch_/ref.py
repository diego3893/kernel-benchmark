import torch


def run(grad, mapping, rois, *, spatial_scale, pooled_height, pooled_width, output_dim, output_shape, **kwargs):
    import math
    _, h, w, _ = output_shape
    result = grad.new_zeros(output_shape)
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
                    ch = int(mapping[r, y, x, k])
                    if end_x > l and end_y > t:
                        area = (end_y-t)*(end_x-l)
                        result[int(roi[0]), t:end_y, l:end_x, ch] += grad[r, y, x, k]/area
    return result
