#define CASE_COUNT 7
#define CASE_WORKSPACE mluOpGetDynamicPointToVoxelForwardWorkspaceSize(h, d[0], d[1], &ctx->size)
#define CASE_CALL mluOpDynamicPointToVoxelForward(h, MLUOP_REDUCE_DMEAN, d[0], p[0], d[1], p[1], work, ctx->size, d[2], p[2], d[3], p[3], d[4], p[4], d[5], p[5], d[6], p[6])
#include "../../case_official.h"
