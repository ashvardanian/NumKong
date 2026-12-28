/**
 *  @file src/capabilities/rvv.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c rvv kernels, defined once for the NumKong library.
 */
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/rvv.h"       // `nk_f32_fma_rvv`
#include "numkong/cast/rvv.h"         // `nk_cast_rvv`
#include "numkong/reduce/rvv.h"       // `nk_reduce_minmax_i8_rvv`
#include "numkong/dot/rvv.h"          // `nk_dot_i8_rvv`
#include "numkong/set/rvv.h"          // `nk_hamming_u1_rvv`
#include "numkong/spatial/rvv.h"      // `nk_angular_i8_rvv`
#include "numkong/curved/rvv.h"       // `nk_bilinear_f32_rvv`
#include "numkong/probability/rvv.h"  // `nk_kullbackleibler_f32_rvv`
#include "numkong/geospatial/rvv.h"   // `nk_sqeuclideans3d_i32_rvv`
#include "numkong/shapes/rvv.h"       // `nk_shapes_pack_f16_rvv`
#include "numkong/alignments/rvv.h"   // `nk_alignment_f64_rvv`
#include "numkong/each/rvv.h"         // `nk_each_sum_i8_rvv`
#include "numkong/trigonometry/rvv.h" // `nk_trig_sin_f32_rvv`
#include "numkong/dots/rvv.h"         // `nk_dots_pack_i8_rvv`
#include "numkong/spatials/rvv.h"     // `nk_angulars_packed_i8_rvv`
#include "numkong/attention/rvv.h"    // `nk_attention_pack_i8_rvv`
