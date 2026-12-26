// Official baseline host code only.
#include "mlu_op.h"

struct DcnContext{
    mluOpHandle_t handle = nullptr;
    mluOpDCNDescriptor_t dcn_desc = nullptr;
    mluOpTensorDescriptor_t d[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    void *workspace = nullptr;
    size_t official_bytes = 0;
    int n_size, hi, wi, ci, ho, wo, co, kh, kw;
    int dg, g, im2col_step, use_mask, use_bias;
};
#define CHECK(call) do{ int status = (int)(call); if(status){ return status; } }while(0)
extern "C" int bench_official_create(DcnContext **result,
                                   int n_size, int hi, int wi, int ci, int ho, int wo, int co,
                                   int kh, int kw, int pad_h, int pad_w, int stride_h, int stride_w,
                                   int dil_h, int dil_w, int dg, int g, int im2col_step,
                                   int use_mask, int use_bias){
    DcnContext *ctx = new DcnContext;
    *result = ctx;
    ctx->n_size = n_size; ctx->hi = hi; ctx->wi = wi; ctx->ci = ci;
    ctx->ho = ho; ctx->wo = wo; ctx->co = co; ctx->kh = kh; ctx->kw = kw;
    ctx->dg = dg; ctx->g = g; ctx->im2col_step = im2col_step;
    ctx->use_mask = use_mask; ctx->use_bias = use_bias;
    int pad[4] = {pad_h, pad_h, pad_w, pad_w};
    int stride[2] = {stride_h, stride_w};
    int dilation[2] = {dil_h, dil_w};
    CHECK(mluOpCreate(&ctx->handle));
    CHECK(mluOpCreateDCNDescriptor(&ctx->dcn_desc));
    CHECK(mluOpSetDCNDescriptor(ctx->dcn_desc, 4, pad, stride, dilation, dg, g, im2col_step, MLUOP_DTYPE_FLOAT));
    for(int i=0; i<6; ++i){ CHECK(mluOpCreateTensorDescriptor(&ctx->d[i])); }
    int ci_pg = ci/g;
    int input_dims[4] = {n_size, hi, wi, ci};
    int offset_dims[4] = {n_size, ho, wo, dg*kh*kw*2};
    int mask_dims[4] = {n_size, ho, wo, dg*kh*kw};
    int weight_dims[4] = {co, kh, kw, ci_pg};
    int output_dims[4] = {n_size, ho, wo, co};
    int bias_dims[1] = {co};
    CHECK(mluOpSetTensorDescriptor(ctx->d[0], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, input_dims));
    CHECK(mluOpSetTensorDescriptor(ctx->d[1], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, offset_dims));
    if(BENCH_ROLE == 0){
        CHECK(mluOpSetTensorDescriptor(ctx->d[2], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, mask_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[3], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, weight_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[4], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 1, bias_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[5], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, output_dims));
        CHECK(mluOpGetDCNForwardWorkspaceSize(ctx->handle, ctx->dcn_desc, ctx->d[0], ctx->d[1],
            ctx->d[2], ctx->d[3], ctx->d[4], ctx->d[5], &ctx->official_bytes));
    }else if(BENCH_ROLE == 1){
        CHECK(mluOpSetTensorDescriptor(ctx->d[2], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, weight_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[3], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, output_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[4], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, input_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[5], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, offset_dims));
        CHECK(mluOpGetDCNBakcwardDataWorkspaceSize(ctx->handle, ctx->dcn_desc, ctx->d[0], ctx->d[1],
            nullptr, ctx->d[2], ctx->d[3], ctx->d[4], ctx->d[5], nullptr, &ctx->official_bytes));
    }else{
        CHECK(mluOpSetTensorDescriptor(ctx->d[2], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, mask_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[3], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, output_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[4], MLUOP_LAYOUT_NHWC, MLUOP_DTYPE_FLOAT, 4, weight_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[5], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 1, bias_dims));
        CHECK(mluOpGetDCNBackwardWeightWorkspaceSize(ctx->handle, ctx->dcn_desc, ctx->d[0], ctx->d[1],
            ctx->d[2], ctx->d[3], ctx->d[4], ctx->d[5], &ctx->official_bytes));
    }
    CHECK(cnrtMalloc(&ctx->workspace, ctx->official_bytes>0 ? ctx->official_bytes : 1));
    return 0;
}
extern "C" int bench_official_launch(DcnContext *ctx, const float *p0, const float *p1,
                                   const float *p2, const float *p3, float *p4, float *p5,
                                   void *raw_queue){
    cnrtQueue_t queue = (cnrtQueue_t)raw_queue;
    CHECK(mluOpSetQueue(ctx->handle, queue));
    if(BENCH_ROLE == 0){
        CHECK(mluOpDCNForward(ctx->handle, ctx->dcn_desc, ctx->d[0], p0, ctx->d[1], p1,
            ctx->d[2], p2, ctx->d[3], p3, ctx->d[4], p4, ctx->workspace, ctx->official_bytes,
            ctx->d[5], p5));
    }else if(BENCH_ROLE == 1){
        CHECK(mluOpDCNBackwardData(ctx->handle, ctx->dcn_desc, ctx->d[0], p0, ctx->d[1], p1,
            nullptr, nullptr, ctx->d[2], p2, ctx->d[3], p3, ctx->workspace, ctx->official_bytes,
            ctx->d[4], p4, ctx->d[5], p5, nullptr, nullptr));
    }else{
        CHECK(mluOpDCNBackwardWeight(ctx->handle, ctx->dcn_desc, ctx->d[0], p0, ctx->d[1], p1,
            ctx->d[2], p2, ctx->d[3], p3, ctx->workspace, ctx->official_bytes,
            ctx->d[4], p4, ctx->d[5], p5));
    }
    return 0;
}
extern "C" int bench_official_destroy(DcnContext *ctx){
    if(ctx){
        for(int i=0; i<6; ++i){
            if(ctx->d[i]){ mluOpDestroyTensorDescriptor(ctx->d[i]); }
        }
        if(ctx->dcn_desc){ mluOpDestroyDCNDescriptor(ctx->dcn_desc); }
        if(ctx->handle){ mluOpDestroy(ctx->handle); }
        if(ctx->workspace){ cnrtFree(ctx->workspace); }
        delete ctx;
    }
    return 0;
}
