"""Multi-scale deformable attention backward mathematical reference, without MLU-OPS calls."""
import torch


def backward_core(value, spatial_shapes, level_start_index, sampling_loc, attn_weight, grad_output):
    batch, num_keys, heads, channels = value.shape
    levels = spatial_shapes.shape[0]
    queries = sampling_loc.shape[1]
    points = sampling_loc.shape[4]
    device = value.device
    dtype = value.dtype
    value_flat = value.reshape(-1)
    grad_value_flat = grad_output.new_zeros(batch*num_keys*heads*channels)
    grad_sampling_loc = grad_output.new_zeros(sampling_loc.shape)
    grad_attn_weight = grad_output.new_zeros(attn_weight.shape)
    b_view = torch.arange(batch, device=device, dtype=torch.long).view(batch, 1, 1, 1, 1, 1)
    h_view = torch.arange(heads, device=device, dtype=torch.long).view(1, 1, heads, 1, 1, 1)
    c_view = torch.arange(channels, device=device, dtype=torch.long).view(1, 1, 1, 1, 1, channels)
    go_view = grad_output.unsqueeze(3).unsqueeze(4)
    for l in range(levels):
        h_sp = spatial_shapes[l, 0].to(torch.long)
        w_sp = spatial_shapes[l, 1].to(torch.long)
        start = level_start_index[l].to(torch.long)
        h_f = h_sp.to(dtype)
        w_f = w_sp.to(dtype)
        loc = sampling_loc[:, :, :, l, :, :]
        aw = attn_weight[:, :, :, l, :]
        h_im = loc[..., 1]*h_f-0.5
        w_im = loc[..., 0]*w_f-0.5
        outer = (h_im > -1) & (h_im < h_f) & (w_im > -1) & (w_im < w_f)
        h_low = torch.floor(h_im)
        w_low = torch.floor(w_im)
        lh = h_im-h_low
        lw = w_im-w_low
        hh = 1.0-lh
        hw = 1.0-lw
        h_high = h_low+1
        w_high = w_low+1
        h_stack = torch.stack([h_low, h_low, h_high, h_high], dim=-1)
        w_stack = torch.stack([w_low, w_high, w_low, w_high], dim=-1)
        coef = torch.stack([hh*hw, hh*lw, lh*hw, lh*lw], dim=-1)
        valid = torch.stack([
            outer & (h_low >= 0) & (w_low >= 0),
            outer & (h_low >= 0) & (w_high < w_f),
            outer & (h_high < h_f) & (w_low >= 0),
            outer & (h_high < h_f) & (w_high < w_f),
        ], dim=-1)
        key = start+h_stack.to(torch.long)*w_sp+w_stack.to(torch.long)
        key = key.clamp(0, num_keys-1)
        flat_idx = ((b_view*num_keys+key.unsqueeze(-1))*heads+h_view)*channels+c_view
        vals = value_flat[flat_idx]*valid.unsqueeze(-1).to(dtype)
        dots = (vals*go_view).sum(-1)
        gaw = (dots*coef).sum(-1)
        gh = -hw*dots[..., 0]-lw*dots[..., 1]+hw*dots[..., 2]+lw*dots[..., 3]
        gw = -hh*dots[..., 0]+hh*dots[..., 1]-lh*dots[..., 2]+lh*dots[..., 3]
        grad_attn_weight[:, :, :, l, :] = gaw
        grad_sampling_loc[:, :, :, l, :, 0] = aw*w_f*gw
        grad_sampling_loc[:, :, :, l, :, 1] = aw*h_f*gh
        w4 = coef*valid.to(dtype)*aw.unsqueeze(-1)
        contrib = w4.unsqueeze(-1)*go_view
        grad_value_flat.index_add_(0, flat_idx.reshape(-1), contrib.reshape(-1))
    return grad_value_flat.reshape(batch, num_keys, heads, channels), grad_sampling_loc, grad_attn_weight


def run(value, spatial_shapes, level_start_index, sampling_loc, attn_weight, grad_output, grad_value, grad_sampling_loc, grad_attn_weight):
    gv, gsl, gaw = backward_core(value, spatial_shapes, level_start_index, sampling_loc, attn_weight, grad_output)
    grad_value.copy_(gv)
    grad_sampling_loc.copy_(gsl)
    grad_attn_weight.copy_(gaw)
    return grad_value, grad_sampling_loc, grad_attn_weight
