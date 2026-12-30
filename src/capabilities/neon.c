/**
 *  @file src/capabilities/neon.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c neon kernels, defined once for the NumKong library.
 */
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/neon.h"       // `nk_f32_fma_neon`
#include "numkong/cast/neon.h"         // `nk_cast_neon`
#include "numkong/reduce/neon.h"       // `nk_reduce_minmax_i8_neon`
#include "numkong/dot/neon.h"          // `nk_dot_u1_neon`
#include "numkong/set/neon.h"          // `nk_hamming_u1_neon`
#include "numkong/spatial/neon.h"      // `nk_angular_f32_neon`
#include "numkong/curved/neon.h"       // `nk_bilinear_f64_neon`
#include "numkong/probability/neon.h"  // `nk_kullbackleibler_f32_neon`
#include "numkong/geospatial/neon.h"   // `nk_sqeuclideans3d_i32_neon`
#include "numkong/shapes/neon.h"       // `nk_shapes_pack_f16_neon`
#include "numkong/alignments/neon.h"   // `nk_alignment_f64_neon`
#include "numkong/sparse/neon.h"       // `nk_sparse_dot_u32f32_neon`
#include "numkong/each/neon.h"         // `nk_each_add_u8_neon`
#include "numkong/trigonometry/neon.h" // `nk_trig_sin_f32_neon`
#include "numkong/dots/neon.h"         // `nk_dots_pack_transposed_f16_neon`
#include "numkong/sets/neon.h"         // `nk_define_dots_normalized_entries_`
#include "numkong/spatials/neon.h"     // `nk_define_dots_packed_block_scaled_`
#include "numkong/attention/neon.h"    // `nk_attention_pack_i8_neon`
