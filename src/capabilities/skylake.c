/**
 *  @file src/capabilities/skylake.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c skylake kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_HASWELL
#define NUMKONG_TARGET_HASWELL 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/cast/skylake.h"         // `nk_cast_skylake`
#include "numkong/reduce/skylake.h"       // `nk_reduce_minmax_i8_skylake`
#include "numkong/dot/skylake.h"          // `nk_dot_i8_skylake`
#include "numkong/spatial/skylake.h"      // `nk_angular_f32_skylake`
#include "numkong/curved/skylake.h"       // `nk_bilinear_f32_skylake`
#include "numkong/probability/skylake.h"  // `nk_kullbackleibler_f32_skylake`
#include "numkong/geospatial/skylake.h"   // `nk_sqeuclideans3d_i32_skylake`
#include "numkong/shapes/skylake.h"       // `nk_shapes_pack_f16_skylake`
#include "numkong/alignments/skylake.h"   // `nk_alignment_f64_skylake`
#include "numkong/each/skylake.h"         // `nk_each_fma_i8_skylake`
#include "numkong/trigonometry/skylake.h" // `nk_trig_sin_f32_skylake`
#include "numkong/dots/skylake.h"         // `nk_dots_pack_transposed_f32_skylake`
#include "numkong/spatials/skylake.h"     // `nk_define_dots_normalized_entries_`
#include "numkong/attention/skylake.h"    // `nk_attention_rope_f32_skylake`
