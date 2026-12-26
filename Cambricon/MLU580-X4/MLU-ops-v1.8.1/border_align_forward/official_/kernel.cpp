#define CASE_COUNT 4
#define CASE_CALL mluOpBorderAlignForward(h, d[0], p[0], d[1], p[1], (int)a[0], d[2], p[2], d[3], p[3])
#include "../../case_official.h"
