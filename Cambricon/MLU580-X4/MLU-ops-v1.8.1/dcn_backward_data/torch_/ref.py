"""Deformable convolution backward-data mathematical reference, without MLU-OPS calls."""
import torch


def _gather(flat, h_idx, w_idx, valid, n_size, hi, wi, ho, wo):
    c = flat.shape[-1]
    idx = (h_idx.to(torch.long).clamp(0, hi-1)*wi+w_idx.to(torch.long).clamp(0, wi-1)).reshape(n_size, ho*wo, 1)
    vals = torch.gather(flat, 1, idx.expand(-1, -1, c)).reshape(n_size, ho, wo, c)
    return vals*valid.unsqueeze(-1).to(flat.dtype)


def backward_data_core(input, offset, weight, grad_output, pad=(1, 1), stride=(1, 1), dilation=(1, 1)):
    n_size, hi, wi, ci = input.shape
    _, ho, wo, _ = offset.shape
    co, kh, kw, ci_pg = weight.shape
    g = ci//ci_pg
    dg = offset.shape[-1]//(2*kh*kw)
    ci_dg = ci//dg
    co_pg = co//g
    m = n_size*ho*wo
    device = input.device
    dtype = input.dtype
    grad_col = input.new_zeros((m, kh*kw, ci))
    grad_out_flat = grad_output.reshape(m, co)
    for grp in range(g):
        grad_out_g = grad_out_flat[:, grp*co_pg:(grp+1)*co_pg]
        w_g = weight[grp*co_pg:(grp+1)*co_pg].reshape(co_pg, kh*kw*ci_pg)
        gc = grad_out_g @ w_g
        grad_col[:, :, grp*ci_pg:(grp+1)*ci_pg] = gc.reshape(m, kh*kw, ci_pg)
    grad_parts = [input.new_zeros(n_size*hi*wi*ci_dg) for _ in range(dg)]
    grad_offset = offset.new_zeros(offset.shape)
    offset_view = offset.reshape(n_size, ho, wo, dg, kh, kw, 2)
    offset_out = grad_offset.reshape(n_size, ho, wo, dg, kh, kw, 2)
    hs = torch.arange(ho, device=device, dtype=dtype).view(1, ho, 1)
    ws = torch.arange(wo, device=device, dtype=dtype).view(1, 1, wo)
    n_view = torch.arange(n_size, device=device, dtype=torch.long).view(n_size, 1, 1)
    c_view = torch.arange(ci_dg, device=device, dtype=torch.long)
    flat_input = input.reshape(n_size, hi*wi, ci)
    for kh_i in range(kh):
        for kw_i in range(kw):
            kpos = kh_i*kw+kw_i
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
                gcol = grad_col[:, kpos, c0:c1].reshape(n_size, ho, wo, ci_dg)
                valid1 = outer & (h_low >= 0) & (w_low >= 0)
                valid2 = outer & (h_low >= 0) & (w_high < wi)
                valid3 = outer & (h_high < hi) & (w_low >= 0)
                valid4 = outer & (h_high < hi) & (w_high < wi)
                for target_h, target_w, wgt, valid in (
                    (h_low, w_low, hh*hw, valid1),
                    (h_low, w_high, hh*lw, valid2),
                    (h_high, w_low, lh*hw, valid3),
                    (h_high, w_high, lh*lw, valid4),
                ):
                    h_idx = target_h.to(torch.long).clamp(0, hi-1)
                    w_idx = target_w.to(torch.long).clamp(0, wi-1)
                    base = (n_view*hi*wi+h_idx*wi+w_idx)*ci_dg
                    idx = base.unsqueeze(-1)+c_view
                    src = gcol*(wgt*valid.to(dtype)).unsqueeze(-1)
                    grad_parts[dg_i].index_add_(0, idx.reshape(-1), src.reshape(-1))
                ch_slice = flat_input[:, :, c0:c1]
                v1 = _gather(ch_slice, h_low, w_low, valid1, n_size, hi, wi, ho, wo)
                v2 = _gather(ch_slice, h_low, w_high, valid2, n_size, hi, wi, ho, wo)
                v3 = _gather(ch_slice, h_high, w_low, valid3, n_size, hi, wi, ho, wo)
                v4 = _gather(ch_slice, h_high, w_high, valid4, n_size, hi, wi, ho, wo)
                weight_h = (-hw.unsqueeze(-1)*v1-lw.unsqueeze(-1)*v2+hw.unsqueeze(-1)*v3+lw.unsqueeze(-1)*v4)
                weight_w = (-hh.unsqueeze(-1)*v1+hh.unsqueeze(-1)*v2-lh.unsqueeze(-1)*v3+lh.unsqueeze(-1)*v4)
                grad_h = (gcol*weight_h).sum(-1)
                grad_w = (gcol*weight_w).sum(-1)
                offset_out[:, :, :, dg_i, kh_i, kw_i, 0] = grad_h
                offset_out[:, :, :, dg_i, kh_i, kw_i, 1] = grad_w
    grad_input = torch.cat([part.reshape(n_size*hi*wi, ci_dg) for part in grad_parts], dim=-1).reshape(n_size, hi, wi, ci)
    return grad_input, grad_offset


def run(input, offset, weight, grad_output, grad_input, grad_offset):
    gi, go = backward_data_core(input, offset, weight, grad_output)
    grad_input.copy_(gi)
    grad_offset.copy_(go)
    return grad_input, grad_offset
