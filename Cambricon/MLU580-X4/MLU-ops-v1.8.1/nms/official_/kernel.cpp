#define CASE_EXTRA mluOpNmsDescriptor_t nms = nullptr;
#define CASE_SETUP status = mluOpCreateNmsDescriptor(&ctx->nms); \
    if(!status){status = mluOpSetNmsDescriptor(ctx->nms, MLUOP_NMS_BOX_DIAGONAL, MLUOP_NMS_OUTPUT_TARGET_INDICES, MLUOP_NMS_ALGO_EXCLUDE_BOUNDARY, MLUOP_NMS_HARD_NMS, a[0], 0.0f, (int)a[2], a[1], 0.0f, 0, false);}
#define CASE_RELEASE if(ctx->nms){mluOpDestroyNmsDescriptor(ctx->nms);}
#define CASE_COUNT 4
#define CASE_WORKSPACE mluOpGetNmsWorkspaceSize(h, ctx->nms, d[0], d[1], &ctx->size)
#define CASE_CALL mluOpNms(h, ctx->nms, d[0], p[0], d[1], p[1], work, ctx->size, d[2], p[2], p[3])
#include "../../case_official.h"
