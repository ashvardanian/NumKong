/**
 *  @file src/capabilities/diamond.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c diamond kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_HASWELL
#define NUMKONG_TARGET_HASWELL 0
#undef NUMKONG_TARGET_SKYLAKE
#define NUMKONG_TARGET_SKYLAKE 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/cast/diamond.h"     // `nk_load_e4m3x32_to_f16x32_diamond_`
#include "numkong/dot/diamond.h"      // `nk_dot_f16_diamond`
#include "numkong/spatial/diamond.h"  // `nk_angular_f16_diamond`
#include "numkong/dots/diamond.h"     // `nk_define_dots_pack_entries_`
#include "numkong/spatials/diamond.h" // `nk_define_dots_packed_block_scaled_`
