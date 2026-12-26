#define CASE_COUNT 2
#define CASE_CALL mluOpLog(h, MLUOP_COMPUTATION_HIGH_PRECISION, MLUOP_LOG_10, d[0], p[0], d[1], p[1])
#include "../../case_official.h"
