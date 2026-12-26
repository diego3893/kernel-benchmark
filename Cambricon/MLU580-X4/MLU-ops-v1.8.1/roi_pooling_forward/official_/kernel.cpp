#define CASE_COUNT 4
#define CASE_CALL mluOpRoiPoolingForward(h, MLUOP_POOLING_MAX, d[0], p[0], d[1], p[1], a[0], d[2], p[2], (int *)p[3])
#include "../../case_official.h"
