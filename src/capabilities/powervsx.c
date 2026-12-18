/**
 *  @file src/capabilities/powervsx.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c powervsx kernels, defined once for the NumKong library.
 */
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/powervsx.h"     // `nk_f32_fma_powervsx`
#include "numkong/cast/powervsx.h"       // `nk_cast_powervsx`
#include "numkong/dot/powervsx.h"        // `nk_dot_i8_powervsx`
#include "numkong/set/powervsx.h"        // `nk_hamming_u1_powervsx`
#include "numkong/spatial/powervsx.h"    // `nk_angular_i8_powervsx`
#include "numkong/geospatial/powervsx.h" // `nk_sqeuclideans3d_i32_powervsx`
#include "numkong/shapes/powervsx.h"     // `nk_shapes_pack_f16_powervsx`
#include "numkong/alignments/powervsx.h" // `nk_alignment_f64_powervsx`
#include "numkong/dots/powervsx.h"       // `nk_dots_pack_transposed_f32_powervsx`
#include "numkong/sets/powervsx.h"       // `nk_define_cross_normalized_packed_`
#include "numkong/spatials/powervsx.h"   // `nk_define_cross_normalized_packed_`
