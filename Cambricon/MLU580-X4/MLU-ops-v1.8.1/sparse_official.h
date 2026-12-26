// Official baseline host code only.
#include "mlu_op.h"
#include <vector>
struct SparseContext{
    mluOpHandle_t handle;
    mluOpTensorDescriptor_t d[4];
    std::vector<int64_t> counts;
    void *workspace = nullptr;
    size_t official_bytes = 0;
    int n, ci, co, offsets, out_elements;
};
#define CHECK(call) do{ int status = (int)(call); if(status){ return status; } }while(0)
extern "C" int bench_official_create(SparseContext **result, int n, int ci, int co, int offsets, const int64_t *counts){
    SparseContext *ctx = new SparseContext;
    *result = ctx;
    ctx->n = n; ctx->ci = ci; ctx->co = co; ctx->offsets = offsets;
    ctx->out_elements = BENCH_ROLE==0 ? n*co : BENCH_ROLE==1 ? n*ci : offsets*ci*co;
    ctx->counts.assign(counts, counts+offsets);
    CHECK(mluOpCreate(&ctx->handle));
    for(int i=0; i<4; ++i){ CHECK(mluOpCreateTensorDescriptor(&ctx->d[i])); }
    int as[2] = {n, BENCH_ROLE==1 ? co : ci};
    int bs[5] = {1, 1, offsets, ci, co};
    int gs[2] = {n, co};
    int ps[3] = {offsets, 2, n};
    int os[2] = {n, BENCH_ROLE==0 ? co : ci};
    CHECK(mluOpSetTensorDescriptor(ctx->d[0], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 2, as));
    if(BENCH_ROLE == 2){
        CHECK(mluOpSetTensorDescriptor(ctx->d[1], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 2, gs));
    }else if(BENCH_ROLE == 0){
        CHECK(mluOpSetTensorDescriptor(ctx->d[1], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 5, bs));
    }else{
        CHECK(mluOpSetTensorDescriptor(ctx->d[1], MLUOP_LAYOUT_HWCN, MLUOP_DTYPE_FLOAT, 4, bs+1));
    }
    CHECK(mluOpSetTensorDescriptor(ctx->d[2], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_INT32, 3, ps));
    if(BENCH_ROLE == 2){
        CHECK(mluOpSetTensorDescriptor(ctx->d[3], MLUOP_LAYOUT_HWCN, MLUOP_DTYPE_FLOAT, 4, bs+1));
        CHECK(mluOpGetIndiceConvolutionBackwardFilterWorkspaceSize(ctx->handle, ctx->d[0], ctx->d[1], ctx->d[2], ctx->d[3], counts, 0, 0, &ctx->official_bytes));
    }else{
        CHECK(mluOpSetTensorDescriptor(ctx->d[3], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 2, os));
        if(BENCH_ROLE == 0){
            CHECK(mluOpGetIndiceConvolutionForwardWorkspaceSize(ctx->handle, ctx->d[0], ctx->d[1], ctx->d[2], ctx->d[3], counts, n, 0, 0, &ctx->official_bytes));
        }else{
            CHECK(mluOpGetIndiceConvolutionBackwardDataWorkspaceSize(ctx->handle, ctx->d[0], ctx->d[1], ctx->d[2], ctx->d[3], counts, 0, &ctx->official_bytes));
        }
    }
    CHECK(cnrtMalloc(&ctx->workspace, ctx->official_bytes>0 ? ctx->official_bytes : 1));
    return 0;
}
extern "C" int bench_official_launch(SparseContext *ctx, const float *a, const float *b, const int *pairs, float *out, void *raw_queue){
    cnrtQueue_t queue = (cnrtQueue_t)raw_queue;
        CHECK(mluOpSetQueue(ctx->handle, queue));
        if(BENCH_ROLE == 0){ CHECK(mluOpIndiceConvolutionForward(ctx->handle, ctx->d[0], a, ctx->d[1], b, ctx->d[2], pairs, ctx->counts.data(), ctx->n, 0, 0, ctx->workspace, ctx->official_bytes, ctx->d[3], out)); }
        if(BENCH_ROLE == 1){ CHECK(mluOpIndiceConvolutionBackwardData(ctx->handle, ctx->d[0], a, ctx->d[1], b, ctx->d[2], pairs, ctx->counts.data(), 0, 0, ctx->workspace, ctx->official_bytes, ctx->d[3], out)); }
        if(BENCH_ROLE == 2){ CHECK(mluOpIndiceConvolutionBackwardFilter(ctx->handle, ctx->d[0], a, ctx->d[1], b, ctx->d[2], pairs, ctx->counts.data(), 0, 0, ctx->workspace, ctx->official_bytes, ctx->d[3], out)); }
        return 0;
}

extern "C" int bench_official_destroy(SparseContext *ctx){
    if(ctx){
        for(int i=0; i<4; ++i){ mluOpDestroyTensorDescriptor(ctx->d[i]); }
        mluOpDestroy(ctx->handle); cnrtFree(ctx->workspace); delete ctx;
    }
    return 0;
}
