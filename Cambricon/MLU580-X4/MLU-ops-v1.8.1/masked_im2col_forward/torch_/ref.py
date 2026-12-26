import torch


def run(image, rows, cols, *, kernel_h, kernel_w, pad_h, pad_w, **kwargs):
    x = torch.nn.functional.pad(image, (pad_w, pad_w+kernel_w, pad_h, pad_h+kernel_h))
    windows = x.unfold(2, kernel_h, 1).unfold(3, kernel_w, 1)
    return windows[0].permute(0, 3, 4, 1, 2)[..., rows.long(), cols.long()].reshape(-1, rows.numel())
