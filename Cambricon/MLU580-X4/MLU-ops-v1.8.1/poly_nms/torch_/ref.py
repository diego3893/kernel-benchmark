import torch


def polygon(row):
    import math
    if len(row) == 4:
        l,t,r,b = row
        return [(l,t),(r,t),(r,b),(l,b)]
    if len(row) == 5:
        x,y,w,h,a = row
        c,s = math.cos(a), math.sin(a)
        return [(x+i*w*c-j*h*s, y+i*w*s+j*h*c)
                for i,j in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]]
    return list(zip(row[:8:2], row[1:8:2]))


def area(p):
    return sum(x*v-y*u for (x,y),(u,v) in zip(p, p[1:]+p[:1]))/2


def overlap(p, q, mode=0):
    a, b = abs(area(p)), area(q)
    if b < 0:
        q = q[::-1]
    for (x,y),(u,v) in zip(q, q[1:]+q[:1]):
        def side(pt):
            return (u-x)*(pt[1]-y)-(v-y)*(pt[0]-x)
        out = []
        for l,r in zip(p, p[1:]+p[:1]):
            s,t = side(l), side(r)
            if s >= 0:
                out.append(l)
            if s*t < 0:
                out.append(tuple(i+(j-i)*s/(s-t) for i,j in zip(l,r)))
        p = out
    inter = abs(area(p))
    den = a if mode else a+abs(b)-inter
    return inter/den if den > 0 else 0.


def run(boxes, *, iou_threshold, output_shape, confidence_threshold=-float("inf"), **kwargs):
    scores = boxes[:, 8]
    shapes = list(map(polygon, boxes.tolist()))
    kept = []
    for i in scores.argsort(descending=True, stable=True).tolist():
        if len(kept) == output_shape[0] or scores[i] <= confidence_threshold:
            break
        if all(overlap(shapes[i], shapes[j]) <= iou_threshold for j in kept):
            kept.append(i)
    out = torch.zeros(output_shape, dtype=torch.int32)
    out[:len(kept)] = torch.tensor(kept, dtype=torch.int32)
    return out, out.new_tensor([len(kept)])
