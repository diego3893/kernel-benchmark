import torch


def run(x, *, scale_factor, **kwargs):
    return torch.fft.rfft(x, dim=-1) * scale_factor
