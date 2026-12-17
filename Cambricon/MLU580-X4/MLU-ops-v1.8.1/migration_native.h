// Host adapter for both the official API and the independent per-op kernel.
#include "mlu_op.h"
#include <new>

struct ZcxContext{
    mluOpHandle_t handle = nullptr;
    mluOpTensorDescriptor_t desc = nullptr;
    cnrtQueue_t queue;
    int count;
    int dtype;
};

extern "C" int zcx_destroy(ZcxContext *ctx){
    int status = 0;
    if(ctx){
        if(ctx->desc){
            status |= (int)mluOpDestroyTensorDescriptor(ctx->desc);
        }
        if(ctx->handle){
            status |= (int)mluOpDestroy(ctx->handle);
        }
        delete ctx;
    }
    return status;
}

extern "C" int zcx_create(ZcxContext **result, int count, int dtype){
    if(count<=0 || (dtype!=0 && dtype!=1)){
        return -1;
    }
    ZcxContext *ctx = new(std::nothrow) ZcxContext;
    if(!ctx){
        return -2;
    }
    ctx->count = count;
    ctx->dtype = dtype;
    int status = (int)mluOpCreate(&ctx->handle);
    if(!status){
        status = (int)mluOpCreateTensorDescriptor(&ctx->desc);
    }
    if(!status){
        status = (int)mluOpSetTensorDescriptor(ctx->desc, MLUOP_LAYOUT_ARRAY,
                    dtype==0 ? MLUOP_DTYPE_FLOAT : MLUOP_DTYPE_HALF, 1, &count);
    }
    if(status){
        zcx_destroy(ctx);
        return status;
    }
    *result = ctx;
    return 0;
}

extern "C" int zcx_launch(ZcxContext *ctx, int solution, const void *input, void *output, void *queue){
    if(!ctx || !input || !output || !queue){
        return -1;
    }
    ctx->queue = (cnrtQueue_t)queue;
    if(solution == 0){
        int status = (int)mluOpSetQueue(ctx->handle, ctx->queue);
        return status ? status : (int)ZCX_OFFICIAL(ctx, input, output);
    }
    if(solution != 1){
        return -2;
    }
    cnrtDim3_t dim = {128, 1, 1};
    ZCX_KERNEL<<<dim, cnrtFuncTypeBlock, ctx->queue>>>(input, output, ctx->count, ctx->dtype);
    return 0;
}
