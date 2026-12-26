#include <cnrt.h>
#define CASE_EXTRA mluOpFFTPlan_t plan = nullptr; void *reserve = nullptr;
#define CASE_SETUP size_t bytesNeeded = 0; \
    status = mluOpSetTensorDescriptorOnchipDataType(d[0], MLUOP_DTYPE_FLOAT); \
    if(!status){status = mluOpCreateFFTPlan(&ctx->plan);} \
    if(!status){status = mluOpMakeFFTPlanMany(h, ctx->plan, d[0], d[1], 1, s+4, &bytesNeeded, &ctx->size);} \
    if(!status && bytesNeeded){status = cnrtMalloc(&ctx->reserve, bytesNeeded);} \
    if(!status && bytesNeeded){status = mluOpSetFFTReserveArea(h, ctx->plan, ctx->reserve);}
#define CASE_WORKSPACE 0
#define CASE_RELEASE if(ctx->plan){mluOpDestroyFFTPlan(ctx->plan);} if(ctx->reserve){cnrtFree(ctx->reserve);}
#define CASE_COUNT 2
#define CASE_CALL mluOpExecFFT(h, ctx->plan, p[0], a[0], work, p[1], (int)a[1])
#include "../../case_official.h"
