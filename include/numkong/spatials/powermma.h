/**
 *  @file include/numkong/spatials/powermma.h
 *  @author Ash Vardanian
 *  @date November 12, 2026
 *  @brief Batched spatial distances for the Power ISA 3.1 Matrix-Multiply Assist, finalized in VSX.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_POWERMMA_H
#define NUMKONG_SPATIALS_POWERMMA_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERMMA_

#include "numkong/cast/powervsx.h"    // `nk_load_b128_powervsx_`, `nk_partial_store_b32x4_powervsx_`
#include "numkong/spatial/powervsx.h" // `nk_angular_through_f32_from_dot_powervsx_`
#include "numkong/dots/powermma.h"    // `nk_dots_packed_bf16_powermma`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_POWERMMA // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || \
    NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_E2M1
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("cpu=pwr10"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("cpu=power10")
#endif
#endif

#if NUMKONG_DTYPE_F32
nk_define_cross_normalized_packed_(angular, f32, powermma, f32, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f32_powermma, nk_angular_through_f64_from_dot_powervsx_,
                                   nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_powervsx_,
                                   nk_partial_load_b64x4_powervsx_, nk_store_b256_powervsx_,
                                   nk_partial_store_b64x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, f32, powermma, f32, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f32_powermma, nk_euclidean_through_f64_from_dot_powervsx_,
                                   nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_powervsx_,
                                   nk_partial_load_b64x4_powervsx_, nk_store_b256_powervsx_,
                                   nk_partial_store_b64x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, f32, powermma, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f32_powermma, nk_angular_through_f64_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_powervsx_,
                                      nk_partial_load_b64x4_powervsx_, nk_store_b256_powervsx_,
                                      nk_partial_store_b64x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f32, powermma, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f32_powermma, nk_euclidean_through_f64_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_powervsx_,
                                      nk_partial_load_b64x4_powervsx_, nk_store_b256_powervsx_,
                                      nk_partial_store_b64x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_cross_normalized_packed_(angular, bf16, powermma, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_powermma,
                                   nk_angular_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_bf16_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, bf16, powermma, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_powermma,
                                   nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_bf16_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, bf16, powermma, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_powermma, nk_angular_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, bf16, powermma, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_powermma, nk_euclidean_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_bf16_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_F16
nk_define_cross_normalized_packed_(angular, f16, powermma, f16, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_f16_powermma, nk_angular_through_f32_from_dot_powervsx_,
                                   nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_powervsx_,
                                   nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, f16, powermma, f16, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_f16_powermma, nk_euclidean_through_f32_from_dot_powervsx_,
                                   nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_powervsx_,
                                   nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, f16, powermma, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_powermma, nk_angular_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f16, powermma, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_powermma, nk_euclidean_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_I8
nk_define_cross_normalized_packed_(angular, i8, powermma, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_powermma, nk_angular_through_i32_from_dot_powervsx_,
                                   nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_powervsx_,
                                   nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, i8, powermma, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_powermma, nk_euclidean_through_i32_from_dot_powervsx_,
                                   nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_powervsx_,
                                   nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, i8, powermma, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_powermma, nk_angular_through_i32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, i8, powermma, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_powermma, nk_euclidean_through_i32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_normalized_packed_(angular, u8, powermma, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_powermma, nk_angular_through_u32_from_dot_powervsx_,
                                   nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_powervsx_,
                                   nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, u8, powermma, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_powermma, nk_euclidean_through_u32_from_dot_powervsx_,
                                   nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_powervsx_,
                                   nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, u8, powermma, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_powermma, nk_angular_through_u32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, u8, powermma, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_powermma, nk_euclidean_through_u32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_normalized_packed_(angular, e2m1, powermma, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_powermma,
                                   nk_angular_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e2m1_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 2)
nk_define_cross_normalized_packed_(euclidean, e2m1, powermma, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_powermma,
                                   nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e2m1_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 2)
nk_define_cross_normalized_symmetric_(angular, e2m1, powermma, e2m1x2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_powermma, nk_angular_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e2m1_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 2)
nk_define_cross_normalized_symmetric_(euclidean, e2m1, powermma, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m1_powermma,
                                      nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e2m1_powermma_,
                                      nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 2)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_normalized_packed_(angular, e2m3, powermma, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_powermma,
                                   nk_angular_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e2m3_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, e2m3, powermma, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_powermma,
                                   nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e2m3_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, e2m3, powermma, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_powermma, nk_angular_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e2m3_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e2m3, powermma, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_powermma, nk_euclidean_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e2m3_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_normalized_packed_(angular, e3m2, powermma, e3m2, e3m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e3m2_powermma,
                                   nk_angular_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e3m2_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, e3m2, powermma, e3m2, e3m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e3m2_powermma,
                                   nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e3m2_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, e3m2, powermma, e3m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e3m2_powermma, nk_angular_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e3m2_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e3m2, powermma, e3m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e3m2_powermma, nk_euclidean_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e3m2_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_normalized_packed_(angular, e4m3, powermma, e4m3, e4m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_powermma,
                                   nk_angular_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e4m3_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, e4m3, powermma, e4m3, e4m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_powermma,
                                   nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e4m3_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, e4m3, powermma, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_powermma, nk_angular_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e4m3_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e4m3, powermma, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_powermma, nk_euclidean_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e4m3_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_normalized_packed_(angular, e5m2, powermma, e5m2, e5m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_powermma,
                                   nk_angular_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e5m2_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_packed_(euclidean, e5m2, powermma, e5m2, e5m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_powermma,
                                   nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_reduce_sumsq_e5m2_powermma_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(angular, e5m2, powermma, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_powermma, nk_angular_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e5m2_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e5m2, powermma, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_powermma, nk_euclidean_through_f32_from_dot_powervsx_,
                                      nk_dots_reduce_sumsq_e5m2_powermma_, nk_load_b128_powervsx_,
                                      nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                      nk_partial_store_b32x4_powervsx_, 1)
#endif

#if NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || \
    NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_E2M1
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_POWERMMA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERMMA_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_SPATIALS_POWERMMA_H
