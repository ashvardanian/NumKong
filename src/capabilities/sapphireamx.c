/**
 *  @file src/capabilities/sapphireamx.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c sapphireamx kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_HASWELL
#define NUMKONG_TARGET_HASWELL 0
#undef NUMKONG_TARGET_SKYLAKE
#define NUMKONG_TARGET_SKYLAKE 0
#undef NUMKONG_TARGET_ICELAKE
#define NUMKONG_TARGET_ICELAKE 0
#undef NUMKONG_TARGET_GENOA
#define NUMKONG_TARGET_GENOA 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dots/sapphireamx.h"      // `nk_dots_pack_i8_sapphireamx`
#include "numkong/spatials/sapphireamx.h"  // `nk_angulars_packed_i8_sapphireamx`
#include "numkong/maxsim/sapphireamx.h"    // `nk_maxsim_pack_f32_sapphireamx`
#include "numkong/attention/sapphireamx.h" // `nk_attention_pack_i8_sapphireamx`
