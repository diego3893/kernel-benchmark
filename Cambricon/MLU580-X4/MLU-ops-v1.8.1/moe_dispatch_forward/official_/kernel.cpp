#define CASE_COUNT 6
#define CASE_CALL mluOpMoeDispatchForward(h, d[0], p[0], d[1], p[1], d[2], p[2], d[3], p[3], (int)a[0], (int)a[1], (int)a[2], (int)a[3], d[5], p[5])
#include "../../case_official.h"
