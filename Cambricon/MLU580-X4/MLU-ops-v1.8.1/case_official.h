#pragma once
#include "mlu_op.h"
#include <new>

struct OfficialCase{
#ifdef CASE_EXTRA
    CASE_EXTRA
#endif
#ifdef CASE_CARAFE
    mluOpCarafeDescriptor_t carafe = nullptr;
#endif
    mluOpHandle_t handle = nullptr;
    mluOpTensorDescriptor_t desc[10] = {};
    size_t size = 0;
};

extern "C" void case_destroy(OfficialCase *ctx){
#ifdef CASE_RELEASE
    CASE_RELEASE;
#endif
#ifdef CASE_CARAFE
    if(ctx->carafe){
        mluOpDestroyCarafeDescriptor(ctx->carafe);
    }
#endif
    for(auto desc : ctx->desc){
        if(desc){
            mluOpDestroyTensorDescriptor(desc);
        }
    }
    if(ctx->handle){
        mluOpDestroy(ctx->handle);
    }
    delete ctx;
}

#ifndef CASE_WORKSPACE
#define CASE_WORKSPACE 0
#endif

extern "C" int case_create(OfficialCase **result, int count, const int *shape, const float *a, void *stream, size_t *bytes){
    if(count != CASE_COUNT){
        return -1;
    }
    auto ctx = new(std::nothrow) OfficialCase;
    if(!ctx){
        return -2;
    }
    auto d = ctx->desc;
    const int *s = shape;
    const mluOpDataType_t types[] = {MLUOP_DTYPE_FLOAT, MLUOP_DTYPE_HALF, MLUOP_DTYPE_INT32, MLUOP_DTYPE_INT64, MLUOP_DTYPE_BOOL, MLUOP_DTYPE_BFLOAT16, MLUOP_DTYPE_COMPLEX_FLOAT};
    const mluOpTensorLayout_t layouts[] = {MLUOP_LAYOUT_ARRAY, MLUOP_LAYOUT_NHWC, MLUOP_LAYOUT_NCHW, MLUOP_LAYOUT_NC};
    int status = mluOpCreate(&ctx->handle);
    auto h = ctx->handle;
    if(!status){
        status = mluOpSetQueue(h, (cnrtQueue_t)stream);
    }
    for(int i=0; i<count && !status; ++i){
        const int *s = shape+8*i;
        status = mluOpCreateTensorDescriptor(&d[i]);
        if(!status){
            status = mluOpSetTensorDescriptor(d[i], layouts[s[2]], types[s[1]], s[0], s+3);
        }
    }
#ifdef CASE_CARAFE
    if(!status){
        status = mluOpCreateCarafeDescriptor(&ctx->carafe);
    }
    if(!status){
        status = mluOpSetCarafeDescriptor(ctx->carafe, (int)a[0], (int)a[1], (int)a[2], (int)a[3]);
    }
#endif
#ifdef CASE_SETUP
    if(!status){
        CASE_SETUP;
    }
#endif
    if(!status){
        status = CASE_WORKSPACE;
    }
    if(status){
        case_destroy(ctx);
        return status;
    }
    *result = ctx;
    *bytes = ctx->size;
    return 0;
}

extern "C" int case_launch(OfficialCase *ctx, void **p, const int *s, const float *a, void *, void *work){
    auto h = ctx->handle;
    auto d = ctx->desc;
    return CASE_CALL;
}
