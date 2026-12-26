import torch


def run(px, py, bounds, initial, **kwargs):
    p = initial.clone()
    ans = []
    for i, (a,b,c,d) in enumerate(bounds.tolist()):
        p[i,a,b] = 0
        for r in range(a,c+1):
            for t in range(b,d+1):
                if r > a:
                    p[i,r,t] = p[i,r-1,t] + px[i,r-1,t]
                if t > b:
                    v = p[i,r,t-1] + py[i,r,t-1]
                    p[i,r,t] = torch.logaddexp(p[i,r,t], v) if r > a else v
        ans.append(p[i,c,d])
    return p, torch.stack(ans)
