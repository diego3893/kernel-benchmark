#define CASE_COUNT 4
#define CASE_WORKSPACE mluOpGetMaskedCol2imForwardWorkspaceSize(h, d[0], d[1], d[2], d[3], &ctx->size)
#define CASE_CALL mluOpMaskedCol2imForward(h, d[0], p[0], d[1], p[1], d[2], p[2], ctx->size, work, d[3], p[3])
#include "../../case_official.h"
