/**
 *  @file src/capabilities/apple10.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief The @c apple10 kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_METAL
#define NUMKONG_TARGET_METAL 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/attention/apple10.h" // `nk_attention_pack_i8_apple10`
#include "numkong/dots/apple10.h"      // `nk_define_dots_entries_metal_`
#include "numkong/spatials/apple10.h"  // `nk_define_spatials_entries_metal_`
#include "numkong/shapes/apple10.h"    // `nk_rmsds_packed_f16_apple10`
