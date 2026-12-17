"""Sparse convolution mathematical reference, without MLU-OPS calls."""
import torch

def run(a, b, pairs, counts, output):
    output.zero_()
    for offset, count in enumerate(counts):
        if count == 0:
            continue
        src = pairs[offset,0,:count].long()
        dst = pairs[offset,1,:count].long()
        values = a[src] @ b.reshape(len(counts),a.shape[1],output.shape[1])[offset]
        output.index_add_(0,dst,values)
    return output
