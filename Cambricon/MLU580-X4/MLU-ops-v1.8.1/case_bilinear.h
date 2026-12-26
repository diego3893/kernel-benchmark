#pragma once
// Out-of-range samples contribute zero. The one-pixel halo replicates the edge.
struct Bilinear{
    int pos[4];
    float weight[4];
    float dx[4];
    float dy[4];
};

__mlu_func__ void neighbors(Bilinear *v, float y, float x, int h, int w){
    bool valid = x>=-1 && x<=w && y>=-1 && y<=h;
    x = fminf(w-1, fmaxf(0, x));
    y = fminf(h-1, fmaxf(0, y));
    int l = (int)x;
    int t = (int)y;
    for(int k=0; k<4; ++k){
        int row = t+(k/2 && t+1<h);
        int col = l+(k%2 && l+1<w);
        float wx = k%2 ? x-l : 1.0f-(x-l);
        float wy = k/2 ? y-t : 1.0f-(y-t);
        v->pos[k] = row*w+col;
        v->weight[k] = valid ? wx*wy : 0.0f;
        v->dx[k] = valid ? (k%2 ? wy : -wy) : 0.0f;
        v->dy[k] = valid ? (k/2 ? wx : -wx) : 0.0f;
    }
}
