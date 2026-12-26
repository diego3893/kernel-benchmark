#define CASE_COUNT 3
#define CASE_CALL mluOpRoiAlignBackward_v2(h, d[0], p[0], d[1], p[1], nullptr, nullptr, nullptr, nullptr, a[0], (int)a[1], (bool)a[2], 1, d[2], p[2])
#include "../../case_official.h"
