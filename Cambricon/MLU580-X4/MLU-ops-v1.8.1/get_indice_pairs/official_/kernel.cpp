#define CASE_EXTRA mluOpSparseConvolutionDescriptor_t conv = nullptr;
#define CASE_SETUP int one[] = {1, 1, 1}; int kernel[] = {3, 3, 3}; int space[] = {(int)a[0], (int)a[1], (int)a[2]}; \
    status = mluOpCreateSparseConvolutionDescriptor(&ctx->conv); \
    if(!status){status = mluOpSetSparseConvolutionDescriptor(ctx->conv, 5, 1, one, one, one, space, kernel, space, 1, 0, 0);}
#define CASE_RELEASE if(ctx->conv){mluOpDestroySparseConvolutionDescriptor(ctx->conv);}
#define CASE_COUNT 4
#define CASE_WORKSPACE mluOpGetIndicePairsWorkspaceSize(h, ctx->conv, d[0], d[2], d[1], d[3], &ctx->size)
#define CASE_CALL mluOpGetIndicePairs(h, ctx->conv, d[0], p[0], work, ctx->size, d[2], p[2], d[1], p[1], d[3], p[3])
#include "../../case_official.h"
