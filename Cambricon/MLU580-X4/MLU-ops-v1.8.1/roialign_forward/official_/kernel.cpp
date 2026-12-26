#define CASE_EXTRA mluOpRoiAlignForwardDescriptor_t roi = nullptr;
#define CASE_SETUP status = mluOpCreateRoiAlignForwardDescriptor(&ctx->roi); if(!status){status = mluOpSetRoiAlignForwardDescriptor_v2(ctx->roi, s[20], s[21], (int)a[1], a[0], 1, (bool)a[2]);}
#define CASE_RELEASE if(ctx->roi){mluOpDestroyRoiAlignForwardDescriptor(ctx->roi);}
#define CASE_COUNT 3
#define CASE_CALL mluOpRoiAlignForward_v2(h, ctx->roi, d[0], p[0], d[1], p[1], d[2], p[2], nullptr, nullptr, nullptr, nullptr)
#include "../../case_official.h"
