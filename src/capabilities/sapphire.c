/**
 *  @file src/capabilities/sapphire.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c sapphire kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_SKYLAKE
#define NUMKONG_TARGET_SKYLAKE 0
#undef NUMKONG_TARGET_ICELAKE
#define NUMKONG_TARGET_ICELAKE 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/sapphire.h"       // `nk_f16_fma_sapphire`
#include "numkong/cast/sapphire.h"         // `nk_cast_sapphire`
#include "numkong/each/sapphire.h"         // `nk_each_sum_f16_sapphire`
#include "numkong/trigonometry/sapphire.h" // `nk_trig_sin_f16_sapphire`
