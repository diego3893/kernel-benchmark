import torch


def run(scores, deltas, anchors, variances, shape, *, pre_nms_top_n, post_nms_top_n,
        nms_thresh, min_size, pixel_offset, output_shape, **kwargs):
    off = int(pixel_offset)
    scores = scores.flatten()
    anchors = anchors.reshape(-1, 4)
    delta = deltas.reshape(-1, 4) * variances.reshape(-1, 4)
    wh = anchors[:, 2:] - anchors[:, :2] + off
    mid = anchors[:, :2] + (delta[:, :2]+0.5)*wh
    half = delta[:, 2:].clamp_max(4.13516656).exp()*wh/2
    size = shape.flatten().flip(0)
    lo = (mid-half).minimum(size-off).clamp_min(0)
    hi = (mid+half-off).minimum(size-off).clamp_min(0)
    length = hi-lo+off
    valid = (length >= max(1, min_size)).all(1)
    if pixel_offset:
        valid &= (lo+length/2 <= size).all(1)
    area = length.prod(1)
    keep = []
    for i in scores.argsort(descending=True, stable=True)[:pre_nms_top_n].tolist():
        if not valid[i]:
            continue
        if keep:
            inter = (hi[keep].minimum(hi[i])-lo[keep].maximum(lo[i])+off).clamp_min(0).prod(1)
            if (inter/(area[keep]+area[i]-inter) > nms_thresh).any():
                continue
        keep.append(i)
        if len(keep) == post_nms_top_n:
            break
    boxes = scores.new_zeros(output_shape)
    probs = scores.new_zeros((output_shape[0], 1))
    boxes[:len(keep)] = torch.cat((lo, hi), 1)[keep]
    probs[:len(keep), 0] = scores[keep]
    count = torch.tensor([max(1, len(keep))], dtype=torch.int32)
    return boxes, probs, count, count.clone()
