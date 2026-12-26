#define CASE_COUNT 4
#define CASE_CALL mluOpFocalLossSigmoidBackward(h, MLUOP_COMPUTATION_HIGH_PRECISION, MLUOP_LOSS_REDUCTION_NONE, d[0], p[0], d[1], p[1], d[2], p[2], a[0], a[1], d[3], p[3])
#include "../../case_official.h"
