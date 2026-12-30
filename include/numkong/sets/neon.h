/**
 *  @file include/numkong/sets/neon.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched set operations for NEON.
 *
 *  @sa c/numkong/sets.h
 */
#ifndef NUMKONG_SETS_NEON_H
#define NUMKONG_SETS_NEON_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEON_

#include "numkong/set/neon.h"  // `nk_hamming_u32x4_from_dot_neon_`
#include "numkong/dots/neon.h" // `nk_dots_sum_u1_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_NEON // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SETS
#if NUMKONG_DTYPE_U1
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif
#endif

#if NUMKONG_DTYPE_U1
nk_define_dots_normalized_entries_(hamming, u1, neon, nk_u1x8_t, nk_u32_t, nk_u32_t, nk_u32_t, nk_b128_vec_t,
                                   nk_dots_packed_u1_neon, nk_dots_symmetric_u1_neon, nk_hamming_u32x4_from_dot_neon_,
                                   nk_dots_sum_u1_neon_, nk_load_b128_serial_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_neon_)

nk_define_dots_normalized_entries_(jaccard, u1, neon, nk_u1x8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u1_neon, nk_dots_symmetric_u1_neon, nk_jaccard_f32x4_from_dot_neon_,
                                   nk_dots_sum_u1_neon_, nk_load_b128_serial_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_serial_, nk_partial_store_b32x4_neon_)

#endif

#if NUMKONG_DTYPE_U1
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SETS
#endif // NUMKONG_TARGET_NEON

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEON_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SETS_NEON_H
