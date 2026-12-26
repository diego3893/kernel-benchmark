#define CASE_COUNT 4
#define CASE_WORKSPACE mluOpGetMaskedIm2colForwardWorkspaceSize(h, d[0], d[1], d[2], (int)a[0], (int)a[1], d[3], &ctx->size)
#define CASE_CALL mluOpMaskedIm2colForward(h, d[0], p[0], d[1], p[1], d[2], p[2], (int)a[0], (int)a[1], (int)a[2], (int)a[3], work, ctx->size, d[3], p[3])
#include "../../case_official.h"
