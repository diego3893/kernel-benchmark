#define CASE_CARAFE
#define CASE_COUNT 5
#define CASE_CALL mluOpCarafeBackward(h, ctx->carafe, d[0], p[0], d[1], p[1], d[2], p[2], d[3], p[3], d[4], p[4])
#include "../../case_official.h"
