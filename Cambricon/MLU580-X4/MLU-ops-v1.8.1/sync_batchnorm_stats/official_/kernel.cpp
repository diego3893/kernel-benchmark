#define CASE_COUNT 3
#define CASE_WORKSPACE mluOpGetSyncBatchNormStatsWorkspaceSize(h, d[0], &ctx->size)
#define CASE_CALL mluOpSyncBatchNormStats_v2(h, d[0], p[0], work, ctx->size, a[0], d[1], p[1], d[2], p[2])
#include "../../case_official.h"
