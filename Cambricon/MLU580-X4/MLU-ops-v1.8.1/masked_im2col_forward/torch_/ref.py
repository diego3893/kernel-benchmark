import torch


def run(image, rows, cols, *, kernel_h, kernel_w, pad_h, pad_w, **kwargs):
    # Mask origins may be negative. Check each tap before indexing the image.
    h, w = image.shape[-2:]
    y = rows.long()[None, None, :] - pad_h + torch.arange(kernel_h, device=image.device)[:, None, None]
    x = cols.long()[None, None, :] - pad_w + torch.arange(kernel_w, device=image.device)[None, :, None]
    valid = (y >= 0) & (y < h) & (x >= 0) & (x < w)
    values = image[0, :, y.clamp(0, h-1), x.clamp(0, w-1)]
    return values.masked_fill(~valid, 0).reshape(-1, rows.numel())
