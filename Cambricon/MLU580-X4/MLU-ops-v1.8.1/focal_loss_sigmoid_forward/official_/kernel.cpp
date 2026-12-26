#define CASE_COUNT 3
#define CASE_CALL mluOpFocalLossSigmoidForward(h, MLUOP_COMPUTATION_HIGH_PRECISION, MLUOP_LOSS_REDUCTION_NONE, d[0], p[0], d[1], p[1], nullptr, nullptr, a[0], a[1], d[2], p[2])
#include "../../case_official.h"
