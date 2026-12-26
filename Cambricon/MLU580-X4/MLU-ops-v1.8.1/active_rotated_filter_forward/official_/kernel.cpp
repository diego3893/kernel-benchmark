#define CASE_COUNT 3
#define CASE_WORKSPACE mluOpGetActiveRotatedFilterForwardWorkspaceSize(h, d[0], &ctx->size)
#define CASE_CALL mluOpActiveRotatedFilterForward(h, d[0], p[0], d[1], p[1], work, ctx->size, d[2], p[2])
#include "../../case_official.h"
