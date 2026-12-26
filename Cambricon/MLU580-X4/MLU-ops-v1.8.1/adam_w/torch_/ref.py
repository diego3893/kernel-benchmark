import torch


def run(param, low, m, v, grad, *, lr, beta1, beta2, bias1, bias2, epsilon, weight_decay, scale, **kwargs):
    g = grad.float()/scale
    m = torch.lerp(m, g, 1-beta1)
    v = torch.lerp(v, g.square(), 1-beta2)
    out = param - lr*m/bias1/((v/bias2).sqrt()+epsilon) - lr*weight_decay*param
    return out, out.to(low.dtype), m, v
