/**
 *  @file src/capabilities/svehalf.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c svehalf kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#undef NUMKONG_TARGET_SVE
#define NUMKONG_TARGET_SVE 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dot/svehalf.h"          // `nk_dot_f16_svehalf`
#include "numkong/spatial/svehalf.h"      // `nk_angular_f16_svehalf`
#include "numkong/trigonometry/svehalf.h" // `nk_trig_sin_f16_svehalf`
