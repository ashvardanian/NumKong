/**
 *  @file src/capabilities/icelake.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c icelake kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_HASWELL
#define NUMKONG_TARGET_HASWELL 0
#undef NUMKONG_TARGET_SKYLAKE
#define NUMKONG_TARGET_SKYLAKE 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/cast/icelake.h"      // `nk_cast_icelake`
#include "numkong/reduce/icelake.h"    // `nk_reduce_moments_i8_icelake`
#include "numkong/dot/icelake.h"       // `nk_dot_i8_icelake`
#include "numkong/set/icelake.h"       // `nk_hamming_u1_icelake`
#include "numkong/spatial/icelake.h"   // `nk_angular_i8_icelake`
#include "numkong/sparse/icelake.h"    // `nk_sparse_dot_u32f32_icelake`
#include "numkong/each/icelake.h"      // `nk_each_sum_i8_icelake`
#include "numkong/dots/icelake.h"      // `nk_define_cross_packed_shape_`
#include "numkong/sets/icelake.h"      // `nk_define_cross_normalized_packed_`
#include "numkong/spatials/icelake.h"  // `nk_define_cross_normalized_packed_`
#include "numkong/maxsim/icelake.h"    // `nk_maxsim_pack_f32_icelake`
#include "numkong/attention/icelake.h" // `nk_attention_pack_i8_icelake`
