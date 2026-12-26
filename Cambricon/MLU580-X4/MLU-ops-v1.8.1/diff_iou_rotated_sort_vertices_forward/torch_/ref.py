import torch


def run(vertices, mask, counts, *, output_shape, **kwargs):
    def before(a,b):
        x,y = a
        u,v = b
        if abs(x-u)<1e-8 and abs(y-v)<1e-8:
            return False
        diff = abs(x)*x/(x*x+y*y+1e-8)-abs(u)*u/(u*u+v*v+1e-8)
        return (y>0>v) or (y>0 and v>0 and diff>1e-8) or (y<0 and v<0 and diff<1e-8)
    result = []
    for pts, valid, n in zip(vertices.flatten(0,1).tolist(), mask.flatten(0,1).tolist(), counts.flatten().tolist()):
        pad = next((i for i in range(8,len(valid)) if not valid[i]), 0)
        seq = []
        if 3 <= n <= 8:
            for _ in range(n):
                best, idx = (1.,-1e-8), 0
                for j, pt in enumerate(pts):
                    if valid[j] and before(pt,best) and (not seq or before(pts[seq[-1]],pt)):
                        best, idx = pt, j
                seq.append(idx)
            if n == 8 and sum(a==b for a in seq[:4] for b in seq[4:]) == 4:
                seq = seq[:4]
            seq.append(seq[0])
        result.append(seq + [pad]*(9-len(seq)))
    return counts.new_tensor(result).reshape(output_shape)
