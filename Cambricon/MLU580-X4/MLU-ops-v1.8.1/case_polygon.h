#pragma once
struct XY{
    float x, y;
};

__mlu_func__ float side(XY a, XY b, XY p){
    return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);
}

__mlu_func__ float signedArea(XY *v, int n){
    float area = 0;
    for(int i=2; i<n; ++i){
        area += side(v[0], v[i-1], v[i]);
    }
    return area*0.5f;
}

__mlu_func__ void corners(const float *r, XY *v, int kind){
    for(int i=0; i<4; ++i){
        int right = i==1 || i==2;
        int bottom = i>=2;
        if(kind == 4){
            v[i] = {r[right*2], r[bottom*2+1]};
        }else if(kind == 5){
            float u = (right ? 0.5f : -0.5f)*r[2];
            float w = (bottom ? 0.5f : -0.5f)*r[3];
            v[i] = {r[0]+u*cosf(r[4])-w*sinf(r[4]), r[1]+u*sinf(r[4])+w*cosf(r[4])};
        }else{
            v[i] = {r[2*i], r[2*i+1]};
        }
    }
}

// Clip a convex quadrilateral against the four oriented edges of the other.
__mlu_func__ float overlap(const float *a, const float *b, int kind, int mode){
    XY src[12], tmp[12], clip[4];
    corners(a, src, kind);
    corners(b, clip, kind);
    float area = fabsf(signedArea(src, 4));
    float other = signedArea(clip, 4);
    float sign = other<0 ? -1.0f : 1.0f;
    int n = 4;
    for(int k=0; k<4 && n>=3; ++k){
        int m = 0;
        for(int i=0; i<n; ++i){
            XY p = src[i];
            XY q = src[(i+1)%n];
            float u = sign*side(clip[k], clip[(k+1)%4], p);
            float v = sign*side(clip[k], clip[(k+1)%4], q);
            if(u>=0 && m<12){
                tmp[m++] = p;
            }
            if(u*v<0 && m<12){
                float t = u/(u-v);
                tmp[m++] = {p.x+t*(q.x-p.x), p.y+t*(q.y-p.y)};
            }
        }
        n = m;
        for(int i=0; i<n; ++i){
            src[i] = tmp[i];
        }
    }
    float inter = fabsf(signedArea(src, n));
    float denom = mode ? area : area+fabsf(other)-inter;
    return denom>0 ? inter/denom : 0.0f;
}
