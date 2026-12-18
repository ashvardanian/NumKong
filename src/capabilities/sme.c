/**
 *  @file src/capabilities/sme.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c sme kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#undef NUMKONG_TARGET_SVE
#define NUMKONG_TARGET_SVE 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/each/sme.h"      // `nk_exp2_split_f32x_sme_`
#include "numkong/dots/sme.h"      // `nk_dots_pack_i8_sme`
#include "numkong/spatials/sme.h"  // `nk_angulars_packed_i8_sme`
#include "numkong/maxsim/sme.h"    // `nk_maxsim_pack_f16_sme`
#include "numkong/attention/sme.h" // `nk_attention_pack_i8_sme`
