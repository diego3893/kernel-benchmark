// Independent sparse-convolution decomposition: own BANG C vector stages + CNNL GEMM.
// Matrix arithmetic is delegated to CNNL, not claimed as a handwritten GEMM.
#include <bang.h>
#include <cnrt.h>
#include <cnnl.h>
#include "mlu_op.h"
#include <vector>

__mlu_global__ void zcx_sparse_zero(float *out, int count){
    for(int i=taskId; i<count; i+=taskDim){ out[i] = 0; }
}

__mlu_global__ void zcx_sparse_gather(const float *a, const float *b, const int *pairs,
                                     float *ma, float *mb, int n, int ci, int co, int offset, int count){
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

__mlu_global__ void zcx_sparse_scatter(const float *matrix, const int *pairs, float *out,
                                      int n, int ci, int co, int offset, int count){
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

struct SparseContext{
    mluOpHandle_t handle;
    mluOpTensorDescriptor_t d[4];
    cnnlHandle_t cnnl;
    std::vector<int64_t> counts;
    std::vector<cnnlTensorDescriptor_t> ad, bd, cd;
    std::vector<cnnlMatMulAlgo_t> algo;
    cnnlMatMulDescriptor_t matmul;
    void *workspace = nullptr;
    float *ma = nullptr, *mb = nullptr, *mc = nullptr;
    size_t official_bytes = 0, workspace_bytes = 0;
    int n, ci, co, offsets, out_elements;
};

#define CHECK(call) do{ int status = (int)(call); if(status){ return status; } }while(0)

extern "C" int sparse_create(SparseContext **result, int n, int ci, int co, int offsets, const int64_t *counts){
    SparseContext *ctx = new SparseContext;
    *result = ctx;
    ctx->n = n; ctx->ci = ci; ctx->co = co; ctx->offsets = offsets;
    ctx->out_elements = ZCX_ROLE==0 ? n*co : ZCX_ROLE==1 ? n*ci : offsets*ci*co;
    ctx->counts.assign(counts, counts+offsets);
    CHECK(mluOpCreate(&ctx->handle));
    for(int i=0; i<4; ++i){ CHECK(mluOpCreateTensorDescriptor(&ctx->d[i])); }
    int as[2] = {n, ZCX_ROLE==1 ? co : ci};
    int bs[5] = {1, 1, offsets, ci, co};
    int gs[2] = {n, co};
    int ps[3] = {offsets, 2, n};
    int os[2] = {n, ZCX_ROLE==0 ? co : ci};
    CHECK(mluOpSetTensorDescriptor(ctx->d[0], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 2, as));
    if(ZCX_ROLE == 2){
        CHECK(mluOpSetTensorDescriptor(ctx->d[1], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 2, gs));
    }else if(ZCX_ROLE == 0){
        CHECK(mluOpSetTensorDescriptor(ctx->d[1], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 5, bs));
    }else{
        CHECK(mluOpSetTensorDescriptor(ctx->d[1], MLUOP_LAYOUT_HWCN, MLUOP_DTYPE_FLOAT, 4, bs+1));
    }
    CHECK(mluOpSetTensorDescriptor(ctx->d[2], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_INT32, 3, ps));
    if(ZCX_ROLE == 2){
        CHECK(mluOpSetTensorDescriptor(ctx->d[3], MLUOP_LAYOUT_HWCN, MLUOP_DTYPE_FLOAT, 4, bs+1));
        CHECK(mluOpGetIndiceConvolutionBackwardFilterWorkspaceSize(ctx->handle, ctx->d[0], ctx->d[1], ctx->d[2], ctx->d[3], counts, 0, 0, &ctx->official_bytes));
    }else{
        CHECK(mluOpSetTensorDescriptor(ctx->d[3], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 2, os));
        if(ZCX_ROLE == 0){
            CHECK(mluOpGetIndiceConvolutionForwardWorkspaceSize(ctx->handle, ctx->d[0], ctx->d[1], ctx->d[2], ctx->d[3], counts, n, 0, 0, &ctx->official_bytes));
        }else{
            CHECK(mluOpGetIndiceConvolutionBackwardDataWorkspaceSize(ctx->handle, ctx->d[0], ctx->d[1], ctx->d[2], ctx->d[3], counts, 0, &ctx->official_bytes));
        }
    }
    CHECK(cnnlCreate(&ctx->cnnl));
    CHECK(cnnlCreateMatMulDescriptor(&ctx->matmul));
    int tf32 = 0;
    CHECK(cnnlSetMatMulDescAttr(ctx->matmul, CNNL_MATMUL_ALLOW_TF32, &tf32, sizeof(tf32)));
    ctx->workspace_bytes = ctx->official_bytes;
    for(int o=0; o<offsets; ++o){
        int count = counts[o];
        int m = ZCX_ROLE==2 ? ci : count;
        int k = ZCX_ROLE==0 ? ci : ZCX_ROLE==1 ? co : count;
        int cols = ZCX_ROLE==1 ? ci : co;
        cnnlTensorDescriptor_t ad, bd, cd;
        CHECK(cnnlCreateTensorDescriptor(&ad)); CHECK(cnnlCreateTensorDescriptor(&bd)); CHECK(cnnlCreateTensorDescriptor(&cd));
        int ashape[2] = {m, k}, bshape[2] = {k, cols}, cshape[2] = {m, cols};
        CHECK(cnnlSetTensorDescriptor(ad, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, ashape));
        CHECK(cnnlSetTensorDescriptor(bd, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, bshape));
        CHECK(cnnlSetTensorDescriptor(cd, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT, 2, cshape));
        ctx->ad.push_back(ad); ctx->bd.push_back(bd); ctx->cd.push_back(cd);
        cnnlMatMulHeuristicResult_t heuristic; cnnlMatMulAlgo_t algo;
        CHECK(cnnlCreateMatMulHeuristicResult(&heuristic)); CHECK(cnnlCreateMatMulAlgo(&algo));
        int returned = 0;
        CHECK(cnnlGetMatMulAlgoHeuristic(ctx->cnnl, ctx->matmul, ad, bd, cd, cd, nullptr, 1, &heuristic, &returned));
        if(returned != 1){ return -10; }
        size_t bytes = 0;
        CHECK(cnnlGetMatMulHeuristicResult(heuristic, algo, &bytes));
        CHECK(cnnlDestroyMatMulHeuristicResult(heuristic));
        ctx->workspace_bytes = bytes>ctx->workspace_bytes ? bytes : ctx->workspace_bytes;
        ctx->algo.push_back(algo);
    }
    CHECK(cnrtMalloc(&ctx->workspace, ctx->workspace_bytes>0 ? ctx->workspace_bytes : 1));
    size_t size = (size_t)(n+ci+co)*(n+ci+co)*sizeof(float);
    CHECK(cnrtMalloc((void **)&ctx->ma, size)); CHECK(cnrtMalloc((void **)&ctx->mb, size)); CHECK(cnrtMalloc((void **)&ctx->mc, size));
    return 0;
}

extern "C" int sparse_launch(SparseContext *ctx, int solution, const float *a, const float *b, const int *pairs, float *out, void *raw_queue){
    cnrtQueue_t queue = (cnrtQueue_t)raw_queue;
    if(solution == 0){
        CHECK(mluOpSetQueue(ctx->handle, queue));
        if(ZCX_ROLE == 0){ CHECK(mluOpIndiceConvolutionForward(ctx->handle, ctx->d[0], a, ctx->d[1], b, ctx->d[2], pairs, ctx->counts.data(), ctx->n, 0, 0, ctx->workspace, ctx->official_bytes, ctx->d[3], out)); }
        if(ZCX_ROLE == 1){ CHECK(mluOpIndiceConvolutionBackwardData(ctx->handle, ctx->d[0], a, ctx->d[1], b, ctx->d[2], pairs, ctx->counts.data(), 0, 0, ctx->workspace, ctx->official_bytes, ctx->d[3], out)); }
        if(ZCX_ROLE == 2){ CHECK(mluOpIndiceConvolutionBackwardFilter(ctx->handle, ctx->d[0], a, ctx->d[1], b, ctx->d[2], pairs, ctx->counts.data(), 0, 0, ctx->workspace, ctx->official_bytes, ctx->d[3], out)); }
        return 0;
    }
    CHECK(cnnlSetQueue(ctx->cnnl, queue));
    cnrtDim3_t grid = {128, 1, 1};
    zcx_sparse_zero<<<grid, cnrtFuncTypeBlock, queue>>>(out, ctx->out_elements);
    for(int offset=0; offset<ctx->offsets; ++offset){
        int count = ctx->counts[offset];
        zcx_sparse_gather<<<grid, cnrtFuncTypeBlock, queue>>>(a, b, pairs, ctx->ma, ctx->mb, ctx->n, ctx->ci, ctx->co, offset, count);
        float alpha = 1, beta = 0;
        CHECK(cnnlMatMul_v2(ctx->cnnl, ctx->matmul, ctx->algo[offset], &alpha, ctx->ad[offset], ctx->ma, ctx->bd[offset], ctx->mb, &beta, ctx->cd[offset], ctx->mc, ctx->workspace, ctx->workspace_bytes, ctx->cd[offset], ctx->mc));
        zcx_sparse_scatter<<<grid, cnrtFuncTypeBlock, queue>>>(ctx->mc, pairs, out, ctx->n, ctx->ci, ctx->co, offset, count);
    }
    return 0;
}

extern "C" int sparse_destroy(SparseContext *ctx){
    for(int i=0; i<ctx->offsets; ++i){ cnnlDestroyTensorDescriptor(ctx->ad[i]); cnnlDestroyTensorDescriptor(ctx->bd[i]); cnnlDestroyTensorDescriptor(ctx->cd[i]); cnnlDestroyMatMulAlgo(ctx->algo[i]); }
    for(int i=0; i<4; ++i){ mluOpDestroyTensorDescriptor(ctx->d[i]); }
    cnnlDestroyMatMulDescriptor(ctx->matmul); cnnlDestroy(ctx->cnnl); mluOpDestroy(ctx->handle);
    cnrtFree(ctx->workspace); cnrtFree(ctx->ma); cnrtFree(ctx->mb); cnrtFree(ctx->mc); delete ctx;
    return 0;
}
