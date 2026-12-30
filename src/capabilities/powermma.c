/**
 *  @file src/capabilities/powermma.c
 *  @author Ash Vardanian
 *  @date November 12, 2026
 *  @brief Every family's @c powermma kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_POWERVSX
#define NUMKONG_TARGET_POWERVSX 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dots/powermma.h"     // `nk_dots_pack_i8_powermma`
#include "numkong/spatials/powermma.h" // `nk_define_dots_normalized_entries_`
