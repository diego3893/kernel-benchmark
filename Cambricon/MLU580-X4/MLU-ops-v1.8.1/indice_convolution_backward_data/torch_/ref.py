"""Sparse convolution mathematical reference, without MLU-OPS calls."""
import torch

def run(a, b, pairs, counts, output):
    output.zero_()
    for offset, count in enumerate(counts):
        if count == 0:
            continue
        src = pairs[offset,0,:count].long()
        dst = pairs[offset,1,:count].long()
        filters = b.reshape(len(counts),output.shape[1],a.shape[1])
        values = a[dst] @ filters[offset].T
        output.index_add_(0,src,values)
    return output
