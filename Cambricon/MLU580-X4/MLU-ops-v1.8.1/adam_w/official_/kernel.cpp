#define CASE_EXTRA mluOpAdamWDescriptor_t adam = nullptr;
#define CASE_SETUP status = mluOpCreateAdamWDescriptor(&ctx->adam); \
    if(!status){status = mluOpSetAdamWDescAttr(ctx->adam, MLUOP_ADAMW_WEIGHT_DECAY, a+6, sizeof(float));} \
    if(!status){status = mluOpSetAdamWDescAttr(ctx->adam, MLUOP_ADAMW_GRAD_SCALE, a+7, sizeof(float));}
#define CASE_RELEASE if(ctx->adam){mluOpDestroyAdamWDescriptor(ctx->adam);}
#define CASE_COUNT 9
#define CASE_CALL mluOpAdamW(h, ctx->adam, d[5], p[5], d[6], p[6], d[7], p[7], d[8], p[8], d[4], p[4], a[0], a[1], a[2], a[3], a[4], a[5])
#include "../../case_official.h"
