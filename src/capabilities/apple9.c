/**
 *  @file src/capabilities/apple9.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief The @c apple9 kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_METAL
#define NUMKONG_TARGET_METAL 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/attention/apple9.h" // `nk_attention_pack_f16_apple9`
#include "numkong/dots/apple9.h"      // `nk_define_dots_entries_metal_`
#include "numkong/spatials/apple9.h"  // `nk_define_spatials_entries_metal_`
