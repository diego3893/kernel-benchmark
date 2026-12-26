import torch


def run(x, *, h_mask, w_mask, psa_type, output_shape, **kwargs):
    b, h, w, _ = x.shape
    result = x.new_zeros(output_shape)
    for y in range(h):
        for z in range(w):
            for i in range(h_mask):
                for j in range(w_mask):
                    r, c = y+i-h_mask//2, z+j-w_mask//2
                    if 0 <= r < h and 0 <= c < w:
                        dense = (slice(None), r, c, y*w+z) if psa_type else (slice(None), y, z, r*w+c)
                        local = (slice(None), y, z, i*w_mask+j)
                        result[dense] = x[local]
    return result
