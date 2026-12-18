/**
 *  @file include/numkong/sets/powervsx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief Batched set operations for Power VSX.
 *
 *  @sa c/numkong/sets.h
 */
#ifndef NUMKONG_SETS_POWERVSX_H
#define NUMKONG_SETS_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/set/powervsx.h" // `nk_hamming_u32x4_from_dot_powervsx_`
#include "numkong/dots/powervsx.h" // `nk_load_b128_powervsx_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_POWERVSX // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SETS
#if NUMKONG_DTYPE_U1
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif
#endif

#if NUMKONG_DTYPE_U1
nk_define_cross_normalized_packed_(hamming, u1, powervsx, u1x8, u1x8, u32, /*norm_value_type=*/u32, u32, nk_b128_vec_t,
                                   nk_dots_packed_u1_powervsx, nk_hamming_u32x4_from_dot_powervsx_,
                                   nk_dots_reduce_sum_u1_serial_, nk_load_b128_powervsx_,
                                   nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_,
                                   /*dimensions_per_value=*/8)

nk_define_cross_normalized_packed_(jaccard, u1, powervsx, u1x8, u1x8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u1_powervsx, nk_jaccard_f32x4_from_dot_powervsx_,
                                   nk_dots_reduce_sum_u1_serial_, nk_load_b128_powervsx_,
                                   nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_,
                                   /*dimensions_per_value=*/8)

nk_define_cross_normalized_symmetric_(hamming, u1, powervsx, u1x8, u32, /*norm_value_type=*/u32, u32, nk_b128_vec_t,
                                      nk_dots_symmetric_u1_powervsx, nk_hamming_u32x4_from_dot_powervsx_,
                                      nk_dots_reduce_sum_u1_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_,
                                      /*dimensions_per_value=*/8)

nk_define_cross_normalized_symmetric_(jaccard, u1, powervsx, u1x8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u1_powervsx, nk_jaccard_f32x4_from_dot_powervsx_,
                                      nk_dots_reduce_sum_u1_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_,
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
#endif // NUMKONG_TARGET_POWERVSX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERVSX_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_SETS_POWERVSX_H
