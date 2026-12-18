/**
 *  @file src/capabilities/neonbfdot.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c neonbfdot kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/reduce/neonbfdot.h"    // `nk_reduce_moments_bf16_neonbfdot`
#include "numkong/dot/neonbfdot.h"       // `nk_dot_bf16_neonbfdot`
#include "numkong/spatial/neonbfdot.h"   // `nk_angular_bf16_neonbfdot`
#include "numkong/curved/neonbfdot.h"    // `nk_bilinear_bf16_neonbfdot`
#include "numkong/each/neonbfdot.h"      // `nk_each_sum_bf16_neonbfdot`
#include "numkong/dots/neonbfdot.h"      // `nk_dots_packed_bf16_neonbfdot`
#include "numkong/spatials/neonbfdot.h"  // `nk_define_cross_normalized_packed_`
#include "numkong/attention/neonbfdot.h" // `nk_attention_pack_bf16_neonbfdot`
