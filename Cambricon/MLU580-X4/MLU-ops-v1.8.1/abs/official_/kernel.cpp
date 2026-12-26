#define BENCH_OFFICIAL(ctx, input, output) mluOpAbs(ctx->handle, ctx->desc, input, ctx->desc, output)
#include "../../unary_official.h"
