"""Deformable convolution backward-weight mathematical reference, without MLU-OPS calls."""
import torch


def _gather(flat, h_idx, w_idx, valid, n_size, hi, wi, ho, wo):
    c = flat.shape[-1]
    idx = (h_idx.to(torch.long).clamp(0, hi-1)*wi+w_idx.to(torch.long).clamp(0, wi-1)).reshape(n_size, ho*wo, 1)
    vals = torch.gather(flat, 1, idx.expand(-1, -1, c)).reshape(n_size, ho, wo, c)
    return vals*valid.unsqueeze(-1).to(flat.dtype)


def _columns(input, offset, mask, kh, kw, pad, stride, dilation):
    n_size, hi, wi, ci = input.shape
    _, ho, wo, _ = offset.shape
    dg = offset.shape[-1]//(2*kh*kw)
    ci_dg = ci//dg
    device = input.device
    dtype = input.dtype
    flat = input.reshape(n_size, hi*wi, ci)
    columns = input.new_zeros((n_size, ho, wo, kh, kw, ci))
    hs = torch.arange(ho, device=device, dtype=dtype).view(1, ho, 1)
    ws = torch.arange(wo, device=device, dtype=dtype).view(1, 1, wo)
    offset_view = offset.reshape(n_size, ho, wo, dg, kh, kw, 2)
    mask_view = mask.reshape(n_size, ho, wo, dg, kh, kw) if mask is not None else None
    for kh_i in range(kh):
        for kw_i in range(kw):
            for dg_i in range(dg):
                off = offset_view[:, :, :, dg_i, kh_i, kw_i, :]
                h_im = hs*stride[0]-pad[0]+kh_i*dilation[0]+off[..., 0]
                w_im = ws*stride[1]-pad[1]+kw_i*dilation[1]+off[..., 1]
                outer = (h_im > -1) & (h_im < hi) & (w_im > -1) & (w_im < wi)
                h_low = torch.floor(h_im)
                w_low = torch.floor(w_im)
                lh = h_im-h_low
                lw = w_im-w_low
                hh = 1.0-lh
                hw = 1.0-lw
                h_high = h_low+1
                w_high = w_low+1
                c0 = dg_i*ci_dg
                c1 = c0+ci_dg
                ch_slice = flat[:, :, c0:c1]
                v1 = _gather(ch_slice, h_low, w_low, outer & (h_low >= 0) & (w_low >= 0), n_size, hi, wi, ho, wo)
                v2 = _gather(ch_slice, h_low, w_high, outer & (h_low >= 0) & (w_high < wi), n_size, hi, wi, ho, wo)
                v3 = _gather(ch_slice, h_high, w_low, outer & (h_high < hi) & (w_low >= 0), n_size, hi, wi, ho, wo)
                v4 = _gather(ch_slice, h_high, w_high, outer & (h_high < hi) & (w_high < wi), n_size, hi, wi, ho, wo)
                val = (hh*hw).unsqueeze(-1)*v1+(hh*lw).unsqueeze(-1)*v2+(lh*hw).unsqueeze(-1)*v3+(lh*lw).unsqueeze(-1)*v4
                if mask_view is not None:
                    val = val*mask_view[:, :, :, dg_i, kh_i, kw_i].unsqueeze(-1)
                columns[:, :, :, kh_i, kw_i, c0:c1] = val
    return columns, dg


def run(input, offset, mask, grad_output, grad_weight, grad_bias):
    n_size, hi, wi, ci = input.shape
    _, ho, wo, _ = offset.shape
    co, kh, kw, ci_pg = grad_weight.shape
    g = ci//ci_pg
    co_pg = co//g
    columns, _ = _columns(input, offset, mask, kh, kw, (1, 1), (1, 1), (1, 1))
    m = n_size*ho*wo
    cols_flat = columns.reshape(m, kh*kw, ci)
    grad_out_flat = grad_output.reshape(m, co)
    gw_flat = grad_weight.new_zeros((co, kh*kw*ci_pg))
    for grp in range(g):
        grad_out_g = grad_out_flat[:, grp*co_pg:(grp+1)*co_pg]
        cols_g = cols_flat[:, :, grp*ci_pg:(grp+1)*ci_pg].reshape(m, kh*kw*ci_pg)
        gw_flat[grp*co_pg:(grp+1)*co_pg] = grad_out_g.transpose(0, 1) @ cols_g
    grad_weight.copy_(gw_flat.reshape(co, kh, kw, ci_pg))
    grad_bias.copy_(grad_out_flat.sum(0))
    return grad_weight, grad_bias
