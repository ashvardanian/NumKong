/**
 *  @file src/capabilities/sve2.c
 *  @author Ash Vardanian
 *  @date September 28, 2026
 *  @brief Every family's @c sve2 kernels, defined once for the NumKong library.
 */
#undef NUMKONG_TARGET_SVE
#define NUMKONG_TARGET_SVE 0
#include "numkong/numkong.h" // `nk_status_t`

#include "numkong/sparse/sve2.h" // `nk_sparse_dot_u32f32_sve2`
