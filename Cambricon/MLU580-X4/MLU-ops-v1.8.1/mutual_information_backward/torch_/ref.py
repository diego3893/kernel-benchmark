import torch


def run(px, py, bounds, p, upstream, **kwargs):
    gx, gy, grad = torch.zeros_like(px), torch.zeros_like(py), torch.zeros_like(p)
    ans = upstream.clone()
    wx = (p[:, :-1]+px-p[:, 1:]).exp()
    wy = (p[:, :, :-1]+py-p[:, :, 1:]).exp()
    for i, (a,b,c,d) in enumerate(bounds.tolist()):
        grad[i,c,d] = upstream[i]
        for r in range(c,a-1,-1):
            for t in range(d,b-1,-1):
                if r > a:
                    gx[i,r-1,t] = grad[i,r,t]*wx[i,r-1,t]
                    grad[i,r-1,t] += gx[i,r-1,t]
                if t > b:
                    gy[i,r,t-1] = grad[i,r,t]*wy[i,r,t-1]
                    grad[i,r,t-1] += gy[i,r,t-1]
        ans[i] = grad[i,a,b]
    return ans, gx, gy
