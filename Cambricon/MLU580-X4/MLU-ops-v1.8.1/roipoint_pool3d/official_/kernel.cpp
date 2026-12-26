#define CASE_COUNT 5
#define CASE_WORKSPACE mluOpGetRoiPointPool3dWorkspaceSize(h, s[3], s[4], s[20], s[13], s[29], d[0], d[1], d[2], d[3], d[4], &ctx->size)
#define CASE_CALL mluOpRoiPointPool3d(h, s[3], s[4], s[20], s[13], s[29], d[0], p[0], d[1], p[1], d[2], p[2], work, ctx->size, d[3], p[3], d[4], p[4])
#include "../../case_official.h"
