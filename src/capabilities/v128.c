/**
 *  @file src/capabilities/v128.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c v128 kernels, defined once for the NumKong library.
 */
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/v128.h"    // `nk_f32_sqrt_v128`
#include "numkong/cast/v128.h"      // `nk_load_b128_v128_`
#include "numkong/reduce/v128.h"    // `nk_reduce_moments_i8_v128`
#include "numkong/dot/v128.h"       // `nk_dot_i8_v128`
#include "numkong/set/v128.h"       // `nk_hamming_u1_v128`
#include "numkong/spatial/v128.h"   // `nk_angular_u8_v128`
#include "numkong/each/v128.h"      // `nk_each_sum_i8_v128`
#include "numkong/dots/v128.h"      // `nk_dots_pack_transposed_bf16_v128`
#include "numkong/sets/v128.h"      // `nk_define_cross_normalized_packed_`
#include "numkong/spatials/v128.h"  // `nk_define_cross_normalized_packed_`
#include "numkong/maxsim/v128.h"    // `nk_maxsim_moments_f32x4x2_v128_`
#include "numkong/attention/v128.h" // `nk_attention_load_bf16x4_v128_`
