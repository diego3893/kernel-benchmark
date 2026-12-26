import torch


def run(grad, rois, argmax, *, output_shape, **kwargs):
    b, h, w, c = output_shape
    result = grad.new_zeros((b, h*w, c))
    for i, roi in enumerate(rois):
        idx = argmax[i].reshape(-1, c).long()
        src = grad[i].reshape(-1, c).masked_fill(idx < 0, 0)
        result[int(roi[0])].scatter_add_(0, idx.clamp_min(0), src)
    return result.reshape(output_shape)
