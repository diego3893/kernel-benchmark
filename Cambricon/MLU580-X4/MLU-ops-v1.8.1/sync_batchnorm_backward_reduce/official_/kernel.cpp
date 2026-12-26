#define CASE_COUNT 9
#define CASE_WORKSPACE mluOpGetSyncBatchNormBackwardReduceWorkspaceSize(h, d[1], &ctx->size)
#define CASE_CALL mluOpSyncBatchNormBackwardReduce_v2(h, d[0], p[0], d[1], p[1], d[2], p[2], d[3], p[3], work, ctx->size, d[7], p[7], d[8], p[8], d[5], p[5], d[6], p[6], true, true, true)
#include "../../case_official.h"
