import torch


def run(sizes, ratios, variances, maxima, *, height, width, im_height, im_width,
        step_h, step_w, offset, clip, min_max_aspect_ratios_order, **kwargs):
    extents = []
    for s, m in zip(sizes, maxima):
        big = (s*m).sqrt().repeat(2)
        boxes = [torch.stack((s*t.sqrt(), s/t.sqrt())) for t in ratios]
        boxes.insert(1 if min_max_aspect_ratios_order else len(boxes), big)
        extents.extend(boxes)
    half = torch.stack(extents)/2
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    center = torch.stack(((x+offset)*step_w, (y+offset)*step_h), -1).unsqueeze(-2)
    boxes = torch.cat((center-half, center+half), -1) / torch.tensor([im_width, im_height]*2)
    return boxes.clamp(0, 1) if clip else boxes, variances.expand_as(boxes).contiguous()
