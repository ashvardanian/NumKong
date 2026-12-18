/**
 *  @file include/numkong/sets/haswell.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief AVX2 batched set operations for Haswell.
 *
 *  @sa c/numkong/sets.h
 */
#ifndef NUMKONG_SETS_HASWELL_H
#define NUMKONG_SETS_HASWELL_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/set/haswell.h" // `nk_hamming_u32x4_from_dot_haswell_`
#include "numkong/dots/serial.h" // `nk_define_cross_normalized_packed_`, `nk_dots_reduce_sum_u1_haswell_`
#include "numkong/dots/haswell.h" // `nk_dots_reduce_sum_u1_haswell_`
#include "numkong/cast/haswell.h" // `nk_load_b128_haswell_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_HASWELL // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SETS
#if NUMKONG_DTYPE_U1
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "popcnt")
#endif
#endif

#if NUMKONG_DTYPE_U1
nk_define_cross_normalized_packed_(hamming, u1, haswell, u1x8, u1x8, u32, /*norm_value_type=*/u32, u32, nk_b128_vec_t,
                                   nk_dots_packed_u1_haswell, nk_hamming_u32x4_from_dot_haswell_,
                                   nk_dots_reduce_sum_u1_haswell_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, /*dimensions_per_value=*/8)

nk_define_cross_normalized_packed_(jaccard, u1, haswell, u1x8, u1x8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u1_haswell, nk_jaccard_f32x4_from_dot_haswell_,
                                   nk_dots_reduce_sum_u1_haswell_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_, /*dimensions_per_value=*/8)

nk_define_cross_normalized_symmetric_(hamming, u1, haswell, u1x8, u32, /*norm_value_type=*/u32, u32, nk_b128_vec_t,
                                      nk_dots_symmetric_u1_haswell, nk_hamming_u32x4_from_dot_haswell_,
                                      nk_dots_reduce_sum_u1_haswell_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_,
                                      /*dimensions_per_value=*/8)

nk_define_cross_normalized_symmetric_(jaccard, u1, haswell, u1x8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u1_haswell, nk_jaccard_f32x4_from_dot_haswell_,
                                      nk_dots_reduce_sum_u1_haswell_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_haswell_,
                                      /*dimensions_per_value=*/8)
#endif

#if NUMKONG_DTYPE_U1
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SETS
#endif // NUMKONG_TARGET_HASWELL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SETS_HASWELL_H
