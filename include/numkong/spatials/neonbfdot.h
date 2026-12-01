/**
 *  @file include/numkong/spatials/neonbfdot.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for NEON BF16 dot product.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_NEONBFDOT_H
#define NUMKONG_SPATIALS_NEONBFDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONBFDOT_

#include "numkong/spatial/neon.h"
#include "numkong/dots/neonbfdot.h"

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_NEONBFDOT // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_BF16
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+bf16")
#endif
#endif

#if NUMKONG_DTYPE_BF16
nk_define_cross_normalized_packed_(angular, bf16, neonbfdot, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_neonbfdot, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_bf16_neonbfdot_, nk_load_b128_neon_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_neon_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_packed_(euclidean, bf16, neonbfdot, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_neonbfdot,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_reduce_sumsq_bf16_neonbfdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_serial_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, bf16, neonbfdot, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_neonbfdot, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_bf16_neonbfdot_, nk_load_b128_neon_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_neon_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, bf16, neonbfdot, bf16, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_bf16_neonbfdot,
                                      nk_euclidean_through_f32_from_dot_neon_, nk_dots_reduce_sumsq_bf16_neonbfdot_,
                                      nk_load_b128_neon_, nk_partial_load_b32x4_serial_, nk_store_b128_neon_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_BF16
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_NEONBFDOT

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONBFDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIALS_NEONBFDOT_H
