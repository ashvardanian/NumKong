/**
 *  @file src/capabilities/neonsdot.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c neonsdot kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/reduce/neonsdot.h"    // `nk_reduce_moments_i8_neonsdot`
#include "numkong/dot/neonsdot.h"       // `nk_dot_i8_neonsdot`
#include "numkong/spatial/neonsdot.h"   // `nk_angular_i8_neonsdot`
#include "numkong/dots/neonsdot.h"      // `nk_define_dots_pack_entries_`
#include "numkong/spatials/neonsdot.h"  // `nk_define_dots_normalized_entries_`
#include "numkong/maxsim/neonsdot.h"    // `nk_maxsim_pack_f32_neonsdot`
#include "numkong/attention/neonsdot.h" // `nk_attention_pack_i8_neonsdot`
