// Official baseline host code only.
#include "mlu_op.h"

struct MsdaContext{
    mluOpHandle_t handle = nullptr;
    mluOpTensorDescriptor_t d[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int batch, num_keys, heads, channels, levels, queries, points, im2col_step;
};
#define CHECK(call) do{ int status = (int)(call); if(status){ return status; } }while(0)
extern "C" int bench_official_create(MsdaContext **result,
                                   int batch, int num_keys, int heads, int channels,
                                   int levels, int queries, int points, int im2col_step){
    MsdaContext *ctx = new MsdaContext;
    *result = ctx;
    ctx->batch = batch; ctx->num_keys = num_keys; ctx->heads = heads;
    ctx->channels = channels; ctx->levels = levels; ctx->queries = queries;
    ctx->points = points; ctx->im2col_step = im2col_step;
    CHECK(mluOpCreate(&ctx->handle));
    for(int i=0; i<9; ++i){ CHECK(mluOpCreateTensorDescriptor(&ctx->d[i])); }
    int value_dims[4] = {batch, num_keys, heads, channels};
    int spatial_dims[2] = {levels, 2};
    int level_dims[1] = {levels};
    int loc_dims[6] = {batch, queries, heads, levels, points, 2};
    int attn_dims[5] = {batch, queries, heads, levels, points};
    int output_dims[4] = {batch, queries, heads, channels};
    CHECK(mluOpSetTensorDescriptor(ctx->d[0], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 4, value_dims));
    CHECK(mluOpSetTensorDescriptor(ctx->d[1], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_INT32, 2, spatial_dims));
    CHECK(mluOpSetTensorDescriptor(ctx->d[2], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_INT32, 1, level_dims));
    CHECK(mluOpSetTensorDescriptor(ctx->d[3], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 6, loc_dims));
    CHECK(mluOpSetTensorDescriptor(ctx->d[4], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 5, attn_dims));
    if(BENCH_ROLE == 0){
        CHECK(mluOpSetTensorDescriptor(ctx->d[5], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 4, output_dims));
    }else{
        CHECK(mluOpSetTensorDescriptor(ctx->d[5], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 4, output_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[6], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 4, value_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[7], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 6, loc_dims));
        CHECK(mluOpSetTensorDescriptor(ctx->d[8], MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT, 5, attn_dims));
    }
    return 0;
}
extern "C" int bench_official_launch(MsdaContext *ctx, const float *value,
                                   const int *spatial_shapes, const int *level_start,
                                   const float *sampling_loc, const float *attn_weight,
                                   const float *grad_output, float *out0, float *out1, float *out2,
                                   void *raw_queue){
    cnrtQueue_t queue = (cnrtQueue_t)raw_queue;
    CHECK(mluOpSetQueue(ctx->handle, queue));
    if(BENCH_ROLE == 0){
        CHECK(mluOpMsDeformAttnForward(ctx->handle, ctx->d[0], value, ctx->d[1], spatial_shapes,
            ctx->d[2], level_start, ctx->d[3], sampling_loc, ctx->d[4], attn_weight,
            ctx->im2col_step, ctx->d[5], out0));
    }else{
        CHECK(mluOpMsDeformAttnBackward(ctx->handle, ctx->d[0], value, ctx->d[1], spatial_shapes,
            ctx->d[2], level_start, ctx->d[3], sampling_loc, ctx->d[4], attn_weight,
            ctx->d[5], grad_output, ctx->im2col_step, ctx->d[6], out0, ctx->d[7], out1,
            ctx->d[8], out2));
    }
    return 0;
}
extern "C" int bench_official_destroy(MsdaContext *ctx){
    if(ctx){
        for(int i=0; i<9; ++i){
            if(ctx->d[i]){ mluOpDestroyTensorDescriptor(ctx->d[i]); }
        }
        if(ctx->handle){ mluOpDestroy(ctx->handle); }
        delete ctx;
    }
    return 0;
}
