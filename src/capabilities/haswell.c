/**
 *  @file src/capabilities/haswell.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c haswell kernels, defined once for the NumKong library.
 */
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/haswell.h"       // `nk_f32_fma_haswell`
#include "numkong/cast/haswell.h"         // `nk_cast_haswell`
#include "numkong/reduce/haswell.h"       // `nk_reduce_minmax_i8_haswell`
#include "numkong/dot/haswell.h"          // `nk_dot_i8_haswell`
#include "numkong/set/haswell.h"          // `nk_hamming_u1_haswell`
#include "numkong/spatial/haswell.h"      // `nk_angular_i8_haswell`
#include "numkong/curved/haswell.h"       // `nk_bilinear_f64_haswell`
#include "numkong/probability/haswell.h"  // `nk_kullbackleibler_f16_haswell`
#include "numkong/geospatial/haswell.h"   // `nk_sqeuclideans3d_i32_haswell`
#include "numkong/shapes/haswell.h"       // `nk_shapes_pack_f16_haswell`
#include "numkong/alignments/haswell.h"   // `nk_alignment_f64_haswell`
#include "numkong/sparse/haswell.h"       // `nk_sparse_dot_u32f32_haswell`
#include "numkong/each/haswell.h"         // `nk_each_sum_i8_haswell`
#include "numkong/trigonometry/haswell.h" // `nk_trig_sin_f32_haswell`
#include "numkong/dots/haswell.h"         // `nk_dots_pack_transposed_f32_haswell`
#include "numkong/sets/haswell.h"         // `nk_define_cross_normalized_packed_`
#include "numkong/spatials/haswell.h"     // `nk_define_cross_normalized_packed_`
#include "numkong/maxsim/haswell.h"       // `nk_maxsim_pack_f32_haswell`
#include "numkong/attention/haswell.h"    // `nk_attention_pack_i8_haswell`
