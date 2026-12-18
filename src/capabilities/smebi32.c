/**
 *  @file src/capabilities/smebi32.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c smebi32 kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_SVE
#define NUMKONG_TARGET_SVE 0
#undef NUMKONG_TARGET_SME
#define NUMKONG_TARGET_SME 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/dots/smebi32.h" // `nk_dots_pack_u1_smebi32`
#include "numkong/sets/smebi32.h" // `nk_hammings_packed_u1_smebi32`
