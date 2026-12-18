/**
 *  @file src/capabilities/v128relaxed.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c v128relaxed kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_V128
#define NUMKONG_TARGET_V128 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/v128relaxed.h"       // `nk_f32_fma_v128relaxed`
#include "numkong/cast/v128relaxed.h"         // `nk_cast_v128relaxed`
#include "numkong/reduce/v128relaxed.h"       // `nk_reduce_minmax_i8_v128relaxed`
#include "numkong/dot/v128relaxed.h"          // `nk_dot_i8_v128relaxed`
#include "numkong/spatial/v128relaxed.h"      // `nk_angular_u8_v128relaxed`
#include "numkong/geospatial/v128relaxed.h"   // `nk_sqeuclideans3d_i32_v128relaxed`
#include "numkong/shapes/v128relaxed.h"       // `nk_shapes_pack_f16_v128relaxed`
#include "numkong/alignments/v128relaxed.h"   // `nk_alignment_f64_v128relaxed`
#include "numkong/each/v128relaxed.h"         // `nk_each_fma_i8_v128relaxed`
#include "numkong/trigonometry/v128relaxed.h" // `nk_trig_sin_f32_v128relaxed`
#include "numkong/dots/v128relaxed.h"         // `nk_dots_pack_transposed_f16_v128relaxed`
#include "numkong/spatials/v128relaxed.h"     // `nk_define_cross_normalized_packed_`
#include "numkong/maxsim/v128relaxed.h"       // `nk_maxsim_pack_f32_v128relaxed`
#include "numkong/attention/v128relaxed.h"    // `nk_attention_pack_i8_v128relaxed`
