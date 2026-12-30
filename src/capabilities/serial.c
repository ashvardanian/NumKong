/**
 *  @file src/capabilities/serial.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c serial kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_SERIAL
#define NUMKONG_TARGET_SERIAL 1
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/memory/serial.h"       // `nk_memory_copy_serial`
#include "numkong/scalar/serial.h"       // `nk_f64_fma_serial`
#include "numkong/cast/serial.h"         // `nk_cast_serial`
#include "numkong/reduce/serial.h"       // `nk_reduce_minmax_i8_serial`
#include "numkong/dot/serial.h"          // `nk_dot_i4_serial`
#include "numkong/set/serial.h"          // `nk_hamming_u1_serial`
#include "numkong/spatial/serial.h"      // `nk_angular_i8_serial`
#include "numkong/curved/serial.h"       // `nk_bilinear_f32_serial`
#include "numkong/probability/serial.h"  // `nk_kullbackleibler_f64_serial`
#include "numkong/geospatial/serial.h"   // `nk_terrain_pack_f32_serial`
#include "numkong/shapes/serial.h"       // `nk_shapes_unpack_f16_to_f32_serial`
#include "numkong/alignments/serial.h"   // `nk_alignment_f64_serial`
#include "numkong/sparse/serial.h"       // `nk_sparse_dot_u32f32_serial`
#include "numkong/each/serial.h"         // `nk_each_add_i8_serial`
#include "numkong/trigonometry/serial.h" // `nk_trig_sin_f32_serial`
#include "numkong/dots/serial.h"         // `nk_dots_pack_transposed_f16_serial`
#include "numkong/sets/serial.h"         // `nk_define_cross_normalized_packed_`
#include "numkong/spatials/serial.h"     // `nk_define_cross_normalized_packed_`
#include "numkong/maxsim/serial.h"       // `nk_maxsim_pack_f32_serial`
#include "numkong/attention/serial.h"    // `nk_attention_pack_i8_serial`
