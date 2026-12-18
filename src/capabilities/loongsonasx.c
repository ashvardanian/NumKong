/**
 *  @file src/capabilities/loongsonasx.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c loongsonasx kernels, defined once for the NumKong library.
 */
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/scalar/loongsonasx.h"   // `nk_f32_sqrt_loongsonasx`
#include "numkong/cast/loongsonasx.h"     // `nk_lasx_castsi128_si256_loongsonasx_`
#include "numkong/dot/loongsonasx.h"      // `nk_dot_i8_loongsonasx`
#include "numkong/set/loongsonasx.h"      // `nk_hamming_u1_loongsonasx`
#include "numkong/spatial/loongsonasx.h"  // `nk_angular_i8_loongsonasx`
#include "numkong/dots/loongsonasx.h"     // `nk_dot_e2m3x32_init_loongsonasx`
#include "numkong/sets/loongsonasx.h"     // `nk_define_cross_normalized_packed_`
#include "numkong/spatials/loongsonasx.h" // `nk_define_cross_normalized_packed_`
