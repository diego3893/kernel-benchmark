#define CASE_CARAFE
#define CASE_COUNT 3
#define CASE_CALL mluOpCarafeForward(h, ctx->carafe, d[0], p[0], d[1], p[1], d[2], p[2])
#include "../../case_official.h"
