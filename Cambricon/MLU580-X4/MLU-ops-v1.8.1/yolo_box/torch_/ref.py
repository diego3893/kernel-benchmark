import torch


def run(x, sizes, anchors, *, class_num, conf_thresh, downsample_ratio, clip_bbox, scale_x_y, **kwargs):
    b, _, h, w = x.shape
    v = x.reshape(b, -1, class_num+5, h*w)
    y, z = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    grid = torch.stack((z, y)).flatten(1)
    wh = sizes.flip(-1)[:, None, :, None].float()
    unit = wh / torch.tensor([w,h])[:, None]
    center = (grid + v[:, :, :2].sigmoid()*scale_x_y + (1-scale_x_y)/2)*unit
    radius = v[:, :, 2:4].exp()*anchors.reshape(-1,2,1)*unit/(2*downsample_ratio)
    lo, hi = center-radius, center+radius
    if clip_bbox:
        lo, hi = lo.clamp_min(0), hi.minimum(wh-1)
    conf = v[:, :, 4:5].sigmoid()
    mask = conf >= conf_thresh
    return torch.cat((lo, hi), 2)*mask, conf*v[:, :, 5:].sigmoid()*mask
