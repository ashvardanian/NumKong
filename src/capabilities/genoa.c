/**
 *  @file src/capabilities/genoa.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c genoa kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_HASWELL
#define NUMKONG_TARGET_HASWELL 0
#undef NUMKONG_TARGET_SKYLAKE
#define NUMKONG_TARGET_SKYLAKE 0
#undef NUMKONG_TARGET_ICELAKE
#define NUMKONG_TARGET_ICELAKE 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/reduce/genoa.h"    // `nk_reduce_moments_bf16_genoa`
#include "numkong/dot/genoa.h"       // `nk_dot_bf16_genoa`
#include "numkong/spatial/genoa.h"   // `nk_angular_bf16_genoa`
#include "numkong/curved/genoa.h"    // `nk_bilinear_bf16_genoa`
#include "numkong/each/genoa.h"      // `nk_each_rmsnorm_bf16_genoa`
#include "numkong/dots/genoa.h"      // `nk_dots_pack_transposed_bf16_genoa`
#include "numkong/spatials/genoa.h"  // `nk_define_cross_normalized_packed_`
#include "numkong/maxsim/genoa.h"    // `nk_maxsim_pack_bf16_genoa`
#include "numkong/attention/genoa.h" // `nk_attention_pack_bf16_genoa`
