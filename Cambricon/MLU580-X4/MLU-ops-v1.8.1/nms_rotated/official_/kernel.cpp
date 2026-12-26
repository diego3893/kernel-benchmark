#define CASE_COUNT 4
#define CASE_WORKSPACE mluOpGetNmsRotatedWorkspaceSize(h, d[0], &ctx->size)
#define CASE_CALL mluOpNmsRotated(h, a[0], d[0], p[0], d[1], p[1], work, ctx->size, d[2], p[2], (int32_t *)p[3])
#include "../../case_official.h"
