import torch


def run(x, shifts, **kwargs):
    # Both MLU-OPS entry points consume the supplied signed shift.
    b, frames, c, hw = x.shape
    shift = shifts.long().repeat_interleave(c // shifts.shape[1], dim=1)
    i = torch.arange(frames, device=x.device)[None, :, None] - shift[:, None, :]
    valid = (i >= 0) & (i < frames)
    idx = i.clamp(0, frames-1).unsqueeze(-1).expand(b, frames, c, hw)
    return torch.gather(x, 1, idx).masked_fill(~valid.unsqueeze(-1), 0)
