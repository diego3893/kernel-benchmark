#define CASE_COUNT 6
#define CASE_WORKSPACE mluOpGetMutualInformationForwardWorkspaceSize(h, d[0], d[1], d[2], d[3], d[4], &ctx->size)
#define CASE_CALL mluOpMutualInformationForward(h, d[0], p[0], d[1], p[1], d[2], p[2], d[4], p[4], work, ctx->size, d[5], p[5])
#include "../../case_official.h"
