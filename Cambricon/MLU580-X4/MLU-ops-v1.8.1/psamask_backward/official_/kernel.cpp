#define CASE_COUNT 2
#define CASE_CALL mluOpPsamaskBackward(h, (int)a[2], d[0], p[0], (int)a[0], (int)a[1], d[1], p[1])
#include "../../case_official.h"
