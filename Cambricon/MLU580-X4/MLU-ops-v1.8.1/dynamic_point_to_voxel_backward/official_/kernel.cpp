#define CASE_COUNT 7
#define CASE_WORKSPACE mluOpGetDynamicPointToVoxelBackwardWorkspaceSize(h, MLUOP_REDUCE_DMAX, d[0], d[1], d[2], d[3], d[4], d[5], &ctx->size)
#define CASE_CALL mluOpDynamicPointToVoxelBackward(h, MLUOP_REDUCE_DMAX, d[0], p[0], d[1], p[1], d[2], p[2], d[3], p[3], d[4], p[4], d[5], p[5], work, ctx->size, d[6], p[6])
#include "../../case_official.h"
