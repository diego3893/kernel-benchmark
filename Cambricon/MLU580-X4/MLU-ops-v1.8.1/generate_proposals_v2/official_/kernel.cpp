#define CASE_COUNT 9
#define CASE_WORKSPACE mluOpGetGenerateProposalsV2WorkspaceSize_v2(h, d[0], (int)a[0], &ctx->size)
#define CASE_CALL mluOpGenerateProposalsV2(h, (int)a[0], (int)a[1], a[2], a[3], a[4], (bool)a[5], d[0], p[0], d[1], p[1], d[4], p[4], d[2], p[2], d[3], p[3], work, ctx->size, d[5], p[5], d[6], p[6], d[7], p[7], p[8])
#include "../../case_official.h"
