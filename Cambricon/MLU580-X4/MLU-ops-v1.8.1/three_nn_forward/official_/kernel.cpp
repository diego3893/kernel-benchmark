#define CASE_COUNT 4
#define CASE_WORKSPACE mluOpGetThreeNNForwardWorkspaceSize(h, d[1], &ctx->size)
#define CASE_CALL mluOpThreeNNForward(h, d[0], p[0], d[1], p[1], work, ctx->size, d[2], p[2], d[3], p[3])
#include "../../case_official.h"
