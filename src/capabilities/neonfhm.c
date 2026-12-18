/**
 *  @file src/capabilities/neonfhm.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c neonfhm kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_NEON
#define NUMKONG_TARGET_NEON 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/reduce/neonfhm.h"    // `nk_reduce_moments_e4m3_neonfhm`
#include "numkong/each/neonfhm.h"      // `nk_each_fma_f16_neonfhm`
#include "numkong/dot/neonfhm.h"       // `nk_dot_f16_neonfhm`
#include "numkong/spatial/neonfhm.h"   // `nk_angular_mxfp8e4m3_neonfhm`
#include "numkong/shapes/neonfhm.h"    // `nk_rmsds_packed_f16_neonfhm`
#include "numkong/dots/neonfhm.h"      // `nk_dots_pack_transposed_f16_neonfhm`
#include "numkong/spatials/neonfhm.h"  // `nk_define_cross_normalized_packed_`
#include "numkong/attention/neonfhm.h" // `nk_attention_pack_f16_neonfhm`
