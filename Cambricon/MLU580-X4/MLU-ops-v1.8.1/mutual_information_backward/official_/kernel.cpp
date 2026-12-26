#define CASE_COUNT 8
#define CASE_WORKSPACE mluOpGetMutualInformationBackwardWorkspaceSize(h, d[0], d[1], d[2], d[3], d[4], true, &ctx->size)
#define CASE_CALL mluOpMutualInformationBackward(h, d[0], p[0], d[1], p[1], d[2], p[2], d[3], p[3], d[5], p[5], true, work, ctx->size, d[6], p[6], d[7], p[7])
#include "../../case_official.h"
