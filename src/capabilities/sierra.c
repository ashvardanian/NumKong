/**
 *  @file src/capabilities/sierra.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c sierra kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_HASWELL
#define NUMKONG_TARGET_HASWELL 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/reduce/sierra.h"   // `nk_reduce_moments_i8_sierra`
#include "numkong/dot/sierra.h"      // `nk_dot_i8_sierra`
#include "numkong/spatial/sierra.h"  // `nk_angular_i8_sierra`
#include "numkong/dots/sierra.h"     // `nk_define_dots_pack_entries_`
#include "numkong/spatials/sierra.h" // `nk_define_dots_normalized_entries_`
