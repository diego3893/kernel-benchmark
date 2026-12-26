#define BENCH_OFFICIAL(ctx, input, output) mluOpSqrt(ctx->handle, MLUOP_COMPUTATION_HIGH_PRECISION, ctx->desc, input, ctx->desc, output)
#include "../../unary_official.h"
