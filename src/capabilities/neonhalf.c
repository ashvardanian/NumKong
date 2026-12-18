/**
 *  @file src/capabilities/neonhalf.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c neonhalf kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/neonhalf.h"       // `nk_f16_fma_neonhalf`
#include "numkong/each/neonhalf.h"         // `nk_each_sum_f16_neonhalf`
#include "numkong/trigonometry/neonhalf.h" // `nk_trig_sin_f16_neonhalf`
