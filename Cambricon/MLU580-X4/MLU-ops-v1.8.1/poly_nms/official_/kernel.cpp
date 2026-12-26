#define CASE_COUNT 3
#define CASE_WORKSPACE mluOpGetPolyNmsWorkspaceSize(h, d[0], &ctx->size)
#define CASE_CALL mluOpPolyNms(h, d[0], p[0], a[0], work, ctx->size, d[1], p[1], p[2])
#include "../../case_official.h"
