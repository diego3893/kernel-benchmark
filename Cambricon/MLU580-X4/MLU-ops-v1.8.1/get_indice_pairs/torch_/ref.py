import torch


def run(indices, **kwargs):
    rows = {tuple(p): i for i, p in enumerate(indices.tolist())}
    pairs = indices.new_full((27, 2, len(indices)), -1)
    counts = indices.new_zeros(27)
    for k in range(27):
        for (b,z,y,x), src in rows.items():
            dst = rows.get((b,z+1-k//9,y+1-k//3%3,x+1-k%3))
            if dst is not None:
                pairs[k,:,int(counts[k])] = indices.new_tensor([src,dst])
                counts[k] += 1
    return indices.clone(), pairs, counts
