#define CASE_COUNT 6
#define CASE_WORKSPACE mluOpGetRoiAwarePool3dForwardWorkspaceSize(h, d[0], d[1], d[2], &ctx->size)
#define CASE_CALL mluOpRoiAwarePool3dForward(h, (int)a[0], s[3], s[11], s[20], d[0], p[0], d[1], p[1], d[2], p[2], work, ctx->size, s[39], s[28], s[29], s[30], d[3], p[3], d[4], p[4], d[5], p[5])
#include "../../case_official.h"
