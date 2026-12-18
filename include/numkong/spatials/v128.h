/**
 *  @file include/numkong/spatials/v128.h
 *  @author Ash Vardanian
 *  @date September 12, 2026
 *  @brief Batched spatial distances for WASM.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_V128_H
#define NUMKONG_SPATIALS_V128_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128_

#include "numkong/spatial/v128.h" // `nk_angular_through_f32_from_dot_v128_`
#include "numkong/dots/v128.h"    // `nk_dots_reduce_sumsq_i8_v128_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_V128 // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif
#endif

#if NUMKONG_DTYPE_BF16
nk_define_cross_normalized_packed_(angular, bf16, v128, bf16, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_bf16_v128, nk_angular_through_f32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, bf16, v128, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_v128, nk_angular_through_f32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_v128_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, bf16, v128, bf16, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_bf16_v128, nk_euclidean_through_f32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, bf16, v128, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_v128, nk_euclidean_through_f32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_v128_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_I8
nk_define_cross_normalized_packed_(angular, i8, v128, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_v128, nk_angular_through_i32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_i8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, i8, v128, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_v128, nk_angular_through_i32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_i8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, i8, v128, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_v128, nk_euclidean_through_i32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_i8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, i8, v128, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_v128, nk_euclidean_through_i32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_i8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_normalized_packed_(angular, u8, v128, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_v128, nk_angular_through_u32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_u8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, u8, v128, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_v128, nk_angular_through_u32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_u8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, u8, v128, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_v128, nk_euclidean_through_u32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_u8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, u8, v128, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_v128, nk_euclidean_through_u32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_u8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8
#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_V128

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_SPATIALS_V128_H
