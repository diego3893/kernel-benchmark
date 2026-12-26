// Host adapter for the official MLU-OPS baseline only.
#include "mlu_op.h"
#include <new>

struct BenchContext{
    mluOpHandle_t handle = nullptr;
    mluOpTensorDescriptor_t desc = nullptr;
    cnrtQueue_t queue;
    int count;
    int dtype;
};

extern "C" int bench_official_destroy(BenchContext *ctx){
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

extern "C" int bench_official_create(BenchContext **result, int count, int dtype){
    if(count<=0 || (dtype!=0 && dtype!=1)){
        return -1;
    }
    BenchContext *ctx = new(std::nothrow) BenchContext;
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
        bench_official_destroy(ctx);
        return status;
    }
    *result = ctx;
    return 0;
}

extern "C" int bench_official_launch(BenchContext *ctx, const void *input, void *output, void *queue){
    if(!ctx || !input || !output || !queue){
        return -1;
    }
    int status = (int)mluOpSetQueue(ctx->handle, (cnrtQueue_t)queue);
    return status ? status : (int)BENCH_OFFICIAL(ctx, input, output);
}
