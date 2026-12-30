/**
 *  @file src/capabilities/neonfp8.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c neonfp8 kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dot/neonfp8.h"      // `nk_dot_e4m3_neonfp8`
#include "numkong/spatial/neonfp8.h"  // `nk_angular_e4m3_neonfp8`
#include "numkong/dots/neonfp8.h"     // `nk_define_dots_pack_entries_`
#include "numkong/spatials/neonfp8.h" // `nk_define_dots_normalized_entries_`
