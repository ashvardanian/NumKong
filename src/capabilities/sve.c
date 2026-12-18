/**
 *  @file src/capabilities/sve.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c sve kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/reduce/sve.h"  // `nk_unpoison_f64_sve_`
#include "numkong/dot/sve.h"     // `nk_dot_f32_sve`
#include "numkong/set/sve.h"     // `nk_hamming_u1_sve`
#include "numkong/spatial/sve.h" // `nk_angular_f32_sve`
