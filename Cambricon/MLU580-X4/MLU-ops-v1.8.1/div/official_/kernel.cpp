#define CASE_COUNT 3
#define CASE_CALL mluOpDiv(h, MLUOP_COMPUTATION_HIGH_PRECISION, d[0], p[0], d[1], p[1], d[2], p[2])
#include "../../case_official.h"
