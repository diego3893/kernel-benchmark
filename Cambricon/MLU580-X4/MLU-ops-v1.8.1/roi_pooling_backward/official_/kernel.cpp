#define CASE_COUNT 4
#define CASE_CALL mluOpRoiPoolingBackward(h, MLUOP_POOLING_MAX, d[0], p[0], d[1], p[1], d[2], (const int *)p[2], a[0], d[3], p[3])
#include "../../case_official.h"
