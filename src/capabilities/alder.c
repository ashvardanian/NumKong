/**
 *  @file src/capabilities/alder.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c alder kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_HASWELL
#define NUMKONG_TARGET_HASWELL 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/reduce/alder.h"   // `nk_reduce_moments_u8_alder`
#include "numkong/dot/alder.h"      // `nk_dot_i8_alder`
#include "numkong/spatial/alder.h"  // `nk_angular_i8_alder`
#include "numkong/dots/alder.h"     // `nk_define_cross_packed_shape_`
#include "numkong/spatials/alder.h" // `nk_define_cross_normalized_packed_`
#include "numkong/maxsim/alder.h"   // `nk_maxsim_pack_f32_alder`
