#define CASE_COUNT 7
#define CASE_WORKSPACE mluOpGetVoxelizationWorkspaceSize(h, d[0], d[1], d[2], s[28], s[27], 3, true, d[3], d[4], d[5], d[6], &ctx->size)
#define CASE_CALL mluOpVoxelization(h, d[0], p[0], d[1], p[1], d[2], p[2], s[28], s[27], 3, true, work, ctx->size, d[3], p[3], d[4], p[4], d[5], p[5], d[6], p[6])
#include "../../case_official.h"
