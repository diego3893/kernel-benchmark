// Independent BANG C vector stages and FP32 matrix instruction.
#include <bang.h>
#include <cnrt.h>
#include <vector>
__mlu_global__ void zcx_sparse_zero(float *out, int count){
    for(int i=taskId; i<count; i+=taskDim){ out[i] = 0; }
}

__mlu_global__ void zcx_sparse_gather(const float *a, const float *b, const int *pairs, float *ma, float *mb, int n, int ci, int co, int offset, int count){
    int m = ZCX_ROLE==2 ? ci : count;
    int k = ZCX_ROLE==0 ? ci : ZCX_ROLE==1 ? co : count;
    int cols = ZCX_ROLE==1 ? ci : co;
    const int *src = pairs+offset*2*n;
    const int *dst = src+n;
    for(int i=taskId; i<m*k; i+=taskDim){
        int row = i/k, col = i%k;
        ma[i] = ZCX_ROLE==0 ? a[src[row]*ci+col] :
                ZCX_ROLE==1 ? a[dst[row]*co+col] : a[src[col]*ci+row];
    }
    for(int i=taskId; i<k*cols; i+=taskDim){
        int row = i/cols, col = i%cols;
        mb[i] = ZCX_ROLE==0 ? b[offset*ci*co+row*co+col] :
                ZCX_ROLE==1 ? b[offset*ci*co+col*co+row] : b[dst[row]*co+col];
    }
}

__mlu_global__ void zcx_sparse_scatter(const float *matrix, const int *pairs, float *out, int n, int ci, int co, int offset, int count){
    int cols = ZCX_ROLE==1 ? ci : co;
    int rows = ZCX_ROLE==2 ? ci : count;
    for(int i=taskId; i<rows*cols; i+=taskDim){
        if(ZCX_ROLE == 2){
            out[offset*ci*co+i] = matrix[i];
        }else{
            int side = ZCX_ROLE==0 ? 1 : 0;
            int row = pairs[offset*2*n+side*n+i/cols];
            out[row*cols+i%cols] += matrix[i];
        }
    }
}


// A is row-major MxK; B is row-major KxN. Pack RHS as NxK in WRAM.
__mlu_global__ void zcx_sparse_matmul(const float *a, const float *b, float *c, int m, int k, int n){
    __nram__ float left[16*64], right[64*64], value[16*64], accum[16*64];
    __wram__ float weight[64*64];
    int nt = (n+63)/64;
    for(int tile=taskId; tile<((m+15)/16)*nt; tile+=taskDim){
        int row0 = tile/nt*16, col0 = tile%nt*64;
        __bang_write_value(accum, 16*64, 0.0f);
        for(int begin=0; begin<k; begin+=64){
            __bang_write_value(left, 16*64, 0.0f);
            __bang_write_value(right, 64*64, 0.0f);
            for(int r=0; r<16; ++r){
                for(int t=0; t<64; ++t){
                    if(row0+r<m && begin+t<k){ left[r*64+t] = a[(row0+r)*k+begin+t]; }
                }
            }
            for(int col=0; col<64; ++col){
                for(int t=0; t<64; ++t){
                    if(col0+col<n && begin+t<k){ right[col*64+t] = b[(begin+t)*n+col0+col]; }
                }
            }
            __memcpy(weight, right, sizeof(right), NRAM2WRAM);
            __bang_matmul(value, left, weight, 16, 64, 64);
            __bang_add(accum, accum, value, 16*64);
        }
        for(int r=0; r<16; ++r){
            for(int col=0; col<64; ++col){
                if(row0+r<m && col0+col<n){ c[(row0+r)*n+col0+col] = accum[r*64+col]; }
            }
        }
    }
}

struct SparseContext{
    int n, ci, co, offsets, out_elements;
    std::vector<int64_t> counts;
    float *ma = nullptr, *mb = nullptr, *mc = nullptr;
};
#define CHECK(call) do{ int status = (int)(call); if(status){ return status; } }while(0)
extern "C" int zcx_custom_create(SparseContext **result, int n, int ci, int co, int offsets, const int64_t *counts){
    SparseContext *ctx = new SparseContext;
    *result = ctx;
    ctx->n = n; ctx->ci = ci; ctx->co = co; ctx->offsets = offsets;
    ctx->out_elements = ZCX_ROLE==0 ? n*co : ZCX_ROLE==1 ? n*ci : offsets*ci*co;
    ctx->counts.assign(counts, counts+offsets);
    size_t size = (size_t)(n+ci+co)*(n+ci+co)*sizeof(float);
    CHECK(cnrtMalloc((void **)&ctx->ma, size));
    CHECK(cnrtMalloc((void **)&ctx->mb, size));
    CHECK(cnrtMalloc((void **)&ctx->mc, size));
    return 0;
}
extern "C" int zcx_custom_launch(SparseContext *ctx, const float *a, const float *b, const int *pairs, float *out, void *raw_queue){
    cnrtQueue_t queue = (cnrtQueue_t)raw_queue;
    cnrtDim3_t grid = {128, 1, 1};
    zcx_sparse_zero<<<grid, cnrtFuncTypeBlock, queue>>>(out, ctx->out_elements);
    for(int offset=0; offset<ctx->offsets; ++offset){
        int count = ctx->counts[offset];
        int m = ZCX_ROLE==2 ? ctx->ci : count;
        int k = ZCX_ROLE==0 ? ctx->ci : ZCX_ROLE==1 ? ctx->co : count;
        int cols = ZCX_ROLE==1 ? ctx->ci : ctx->co;
        zcx_sparse_gather<<<grid, cnrtFuncTypeBlock, queue>>>(a, b, pairs, ctx->ma, ctx->mb, ctx->n, ctx->ci, ctx->co, offset, count);
        zcx_sparse_matmul<<<grid, cnrtFuncTypeBlock, queue>>>(ctx->ma, ctx->mb, ctx->mc, m, k, cols);
        zcx_sparse_scatter<<<grid, cnrtFuncTypeBlock, queue>>>(ctx->mc, pairs, out, ctx->n, ctx->ci, ctx->co, offset, count);
    }
    return (int)cnrtGetLastError();
}
extern "C" int zcx_custom_destroy(SparseContext *ctx){
    if(ctx){ cnrtFree(ctx->ma); cnrtFree(ctx->mb); cnrtFree(ctx->mc); delete ctx; }
    return 0;
}
