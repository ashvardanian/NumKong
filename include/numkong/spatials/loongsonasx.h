/**
 *  @file include/numkong/spatials/loongsonasx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief Batched spatial distances for LoongArch LASX, 256-bit.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_LOONGSONASX_H
#define NUMKONG_SPATIALS_LOONGSONASX_H

#if NUMKONG_ARCH_LOONGARCH64_
#if NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_

#include "numkong/spatial/loongsonasx.h" // `nk_angular_through_f32_from_dot_loongsonasx_`
#include "numkong/spatial/serial.h"      // `nk_partial_load_b32x4_serial_`
#include "numkong/dots/loongsonasx.h"    // `nk_dot_state_scaled_f32_loongsonasx_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e2m3, loongsonasx, i8, nk_dot_operand_scaled_e2m3x32_loongsonasx_t,
                                    nk_dot_state_scaled_f32_loongsonasx_t, nk_dot_scaled_f32_init_loongsonasx_,
                                    nk_load_scaled_mxfp6e2m3x32_loongsonasx_, nk_dot_scaled_e2m3x32_update_loongsonasx_,
                                    nk_dot_scaled_f32_reduce_loongsonasx_, nk_angular_f32x4_from_prepared_loongsonasx_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_loongsonasx_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e2m3, loongsonasx, i8, nk_dot_operand_scaled_e2m3x32_loongsonasx_t,
                                    nk_dot_state_scaled_f32_loongsonasx_t, nk_dot_scaled_f32_init_loongsonasx_,
                                    nk_load_scaled_mxfp6e2m3x32_loongsonasx_, nk_dot_scaled_e2m3x32_update_loongsonasx_,
                                    nk_dot_scaled_f32_reduce_loongsonasx_,
                                    nk_euclidean_f32x4_from_relative_loongsonasx_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_loongsonasx_,
                                    nk_euclidean_from_wide_f32_serial_, nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e3m2, loongsonasx, i16, nk_dot_operand_scaled_e3m2x32_loongsonasx_t,
                                    nk_dot_state_scaled_f32_loongsonasx_t, nk_dot_scaled_f32_init_loongsonasx_,
                                    nk_load_scaled_mxfp6e3m2x32_loongsonasx_, nk_dot_scaled_e3m2x32_update_loongsonasx_,
                                    nk_dot_scaled_f32_reduce_loongsonasx_, nk_angular_f32x4_from_prepared_loongsonasx_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_loongsonasx_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e3m2, loongsonasx, i16,
                                    nk_dot_operand_scaled_e3m2x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                    nk_dot_scaled_f32_init_loongsonasx_, nk_load_scaled_mxfp6e3m2x32_loongsonasx_,
                                    nk_dot_scaled_e3m2x32_update_loongsonasx_, nk_dot_scaled_f32_reduce_loongsonasx_,
                                    nk_euclidean_f32x4_from_relative_loongsonasx_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_loongsonasx_,
                                    nk_euclidean_from_wide_f32_serial_, nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e4m3, loongsonasx, bf16, nk_dot_operand_scaled_bf16x32_loongsonasx_t,
                                    nk_dot_state_scaled_f32_loongsonasx_t, nk_dot_scaled_f32_init_loongsonasx_,
                                    nk_load_scaled_bf16x32_loongsonasx_, nk_dot_scaled_bf16x32_update_loongsonasx_,
                                    nk_dot_scaled_f32_reduce_loongsonasx_, nk_angular_f32x4_from_prepared_loongsonasx_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_loongsonasx_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e4m3, loongsonasx, bf16,
                                    nk_dot_operand_scaled_bf16x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                    nk_dot_scaled_f32_init_loongsonasx_, nk_load_scaled_bf16x32_loongsonasx_,
                                    nk_dot_scaled_bf16x32_update_loongsonasx_, nk_dot_scaled_f32_reduce_loongsonasx_,
                                    nk_euclidean_f32x4_from_relative_loongsonasx_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_loongsonasx_,
                                    nk_euclidean_from_wide_f32_serial_, nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e5m2, loongsonasx, bf16, nk_dot_operand_scaled_bf16x32_loongsonasx_t,
                                    nk_dot_state_scaled_f32_loongsonasx_t, nk_dot_scaled_f32_init_loongsonasx_,
                                    nk_load_scaled_bf16x32_loongsonasx_, nk_dot_scaled_bf16x32_update_loongsonasx_,
                                    nk_dot_scaled_f32_reduce_loongsonasx_, nk_angular_f32x4_from_prepared_loongsonasx_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_loongsonasx_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e5m2, loongsonasx, bf16,
                                    nk_dot_operand_scaled_bf16x32_loongsonasx_t, nk_dot_state_scaled_f32_loongsonasx_t,
                                    nk_dot_scaled_f32_init_loongsonasx_, nk_load_scaled_bf16x32_loongsonasx_,
                                    nk_dot_scaled_bf16x32_update_loongsonasx_, nk_dot_scaled_f32_reduce_loongsonasx_,
                                    nk_euclidean_f32x4_from_relative_loongsonasx_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_loongsonasx_,
                                    nk_euclidean_from_wide_f32_serial_, nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_LOONGSONASX // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 || \
    NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 ||  \
    NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 ||     \
    NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("lasx"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("lasx")
#endif
#endif

#if NUMKONG_DTYPE_F32
nk_define_cross_normalized_packed_(angular, f32, loongsonasx, f32, f32, f64, /*norm_value_type=*/f64, f64,
                                   nk_b256_vec_t, nk_dots_packed_f32_loongsonasx,
                                   nk_angular_through_f64_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f32_serial_,
                                   nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_, nk_store_b256_loongsonasx_,
                                   nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, f32, loongsonasx, f32, f32, f64, /*norm_value_type=*/f64, f64,
                                   nk_b256_vec_t, nk_dots_packed_f32_loongsonasx,
                                   nk_euclidean_through_f64_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f32_serial_,
                                   nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_, nk_store_b256_loongsonasx_,
                                   nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, f32, loongsonasx, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f32_loongsonasx, nk_angular_through_f64_from_dot_loongsonasx_,
                                      nk_dots_reduce_sumsq_f32_serial_, nk_load_b256_loongsonasx_,
                                      nk_partial_load_b64x4_serial_, nk_store_b256_loongsonasx_,
                                      nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f32, loongsonasx, f32, f64, /*norm_value_type=*/f64, f64,
                                      nk_b256_vec_t, nk_dots_symmetric_f32_loongsonasx,
                                      nk_euclidean_through_f64_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f32_serial_,
                                      nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_,
                                      nk_store_b256_loongsonasx_, nk_partial_store_b64x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_F64
nk_define_cross_normalized_packed_(angular, f64, loongsonasx, f64, f64, f64, /*norm_value_type=*/f64, f64,
                                   nk_b256_vec_t, nk_dots_packed_f64_loongsonasx,
                                   nk_angular_through_f64_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f64_serial_,
                                   nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_, nk_store_b256_loongsonasx_,
                                   nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, f64, loongsonasx, f64, f64, f64, /*norm_value_type=*/f64, f64,
                                   nk_b256_vec_t, nk_dots_packed_f64_loongsonasx,
                                   nk_euclidean_through_f64_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f64_serial_,
                                   nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_, nk_store_b256_loongsonasx_,
                                   nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, f64, loongsonasx, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f64_loongsonasx, nk_angular_through_f64_from_dot_loongsonasx_,
                                      nk_dots_reduce_sumsq_f64_serial_, nk_load_b256_loongsonasx_,
                                      nk_partial_load_b64x4_serial_, nk_store_b256_loongsonasx_,
                                      nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f64, loongsonasx, f64, f64, /*norm_value_type=*/f64, f64,
                                      nk_b256_vec_t, nk_dots_symmetric_f64_loongsonasx,
                                      nk_euclidean_through_f64_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f64_serial_,
                                      nk_load_b256_loongsonasx_, nk_partial_load_b64x4_serial_,
                                      nk_store_b256_loongsonasx_, nk_partial_store_b64x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_I8
nk_define_cross_normalized_packed_(angular, i8, loongsonasx, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_loongsonasx, nk_angular_through_i32_from_dot_loongsonasx_,
                                   nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_loongsonasx_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, i8, loongsonasx, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_loongsonasx, nk_angular_through_i32_from_dot_loongsonasx_,
                                      nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_loongsonasx_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                      nk_partial_store_b32x4_serial_, 1)

nk_define_cross_normalized_packed_(euclidean, i8, loongsonasx, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_loongsonasx, nk_euclidean_through_i32_from_dot_loongsonasx_,
                                   nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_loongsonasx_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, i8, loongsonasx, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_loongsonasx, nk_euclidean_through_i32_from_dot_loongsonasx_,
                                      nk_dots_reduce_sumsq_i8_serial_, nk_load_b128_loongsonasx_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_normalized_packed_(angular, u8, loongsonasx, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_loongsonasx, nk_angular_through_u32_from_dot_loongsonasx_,
                                   nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_loongsonasx_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, u8, loongsonasx, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_loongsonasx, nk_angular_through_u32_from_dot_loongsonasx_,
                                      nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_loongsonasx_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                      nk_partial_store_b32x4_serial_, 1)

nk_define_cross_normalized_packed_(euclidean, u8, loongsonasx, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_loongsonasx, nk_euclidean_through_u32_from_dot_loongsonasx_,
                                   nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_loongsonasx_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, u8, loongsonasx, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_loongsonasx, nk_euclidean_through_u32_from_dot_loongsonasx_,
                                      nk_dots_reduce_sumsq_u8_serial_, nk_load_b128_loongsonasx_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_cross_normalized_packed_(angular, bf16, loongsonasx, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_loongsonasx,
                                   nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_bf16_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, bf16, loongsonasx, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_loongsonasx,
                                   nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_bf16_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, bf16, loongsonasx, bf16, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_bf16_loongsonasx,
                                      nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_bf16_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, bf16, loongsonasx, bf16, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_bf16_loongsonasx,
                                      nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_bf16_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_F16
nk_define_cross_normalized_packed_(angular, f16, loongsonasx, f16, f32, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_f16_loongsonasx,
                                   nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f16_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, f16, loongsonasx, f16, f32, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_f16_loongsonasx,
                                   nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f16_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, f16, loongsonasx, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_loongsonasx, nk_angular_through_f32_from_dot_loongsonasx_,
                                      nk_dots_reduce_sumsq_f16_serial_, nk_load_b128_loongsonasx_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_loongsonasx_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f16, loongsonasx, f16, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_f16_loongsonasx,
                                      nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_f16_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_normalized_packed_(angular, e2m1, loongsonasx, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_loongsonasx,
                                   nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e2m1_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 2)
nk_define_cross_normalized_packed_(euclidean, e2m1, loongsonasx, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_loongsonasx,
                                   nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e2m1_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 2)
nk_define_cross_normalized_symmetric_(angular, e2m1, loongsonasx, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m1_loongsonasx,
                                      nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e2m1_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 2)
nk_define_cross_normalized_symmetric_(euclidean, e2m1, loongsonasx, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m1_loongsonasx,
                                      nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e2m1_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 2)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_normalized_packed_(angular, e2m3, loongsonasx, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_loongsonasx,
                                   nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e2m3_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_packed_(euclidean, e2m3, loongsonasx, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_loongsonasx,
                                   nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e2m3_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_symmetric_(angular, e2m3, loongsonasx, e2m3, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m3_loongsonasx,
                                      nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e2m3_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e2m3, loongsonasx, e2m3, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m3_loongsonasx,
                                      nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e2m3_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_normalized_packed_(angular, e3m2, loongsonasx, e3m2, e3m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e3m2_loongsonasx,
                                   nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e3m2_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_packed_(euclidean, e3m2, loongsonasx, e3m2, e3m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e3m2_loongsonasx,
                                   nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e3m2_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_symmetric_(angular, e3m2, loongsonasx, e3m2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e3m2_loongsonasx,
                                      nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e3m2_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e3m2, loongsonasx, e3m2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e3m2_loongsonasx,
                                      nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e3m2_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_normalized_packed_(angular, e4m3, loongsonasx, e4m3, e4m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_loongsonasx,
                                   nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e4m3_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_packed_(euclidean, e4m3, loongsonasx, e4m3, e4m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_loongsonasx,
                                   nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e4m3_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_symmetric_(angular, e4m3, loongsonasx, e4m3, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e4m3_loongsonasx,
                                      nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e4m3_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e4m3, loongsonasx, e4m3, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e4m3_loongsonasx,
                                      nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e4m3_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_normalized_packed_(angular, e5m2, loongsonasx, e5m2, e5m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_loongsonasx,
                                   nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e5m2_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_packed_(euclidean, e5m2, loongsonasx, e5m2, e5m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_loongsonasx,
                                   nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e5m2_serial_,
                                   nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                   nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_symmetric_(angular, e5m2, loongsonasx, e5m2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e5m2_loongsonasx,
                                      nk_angular_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e5m2_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e5m2, loongsonasx, e5m2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e5m2_loongsonasx,
                                      nk_euclidean_through_f32_from_dot_loongsonasx_, nk_dots_reduce_sumsq_e5m2_serial_,
                                      nk_load_b128_loongsonasx_, nk_partial_load_b32x4_loongsonasx_,
                                      nk_store_b128_loongsonasx_, nk_partial_store_b32x4_loongsonasx_, 1)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_(angulars, mxfp6e2m3, loongsonasx, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e2m3, loongsonasx, i8, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e2m3, loongsonasx, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e2m3, loongsonasx, i8, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_(angulars, mxfp6e3m2, loongsonasx, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e3m2, loongsonasx, i16, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e3m2, loongsonasx, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e3m2, loongsonasx, i16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_(angulars, mxfp8e4m3, loongsonasx, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e4m3, loongsonasx, bf16, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e4m3, loongsonasx, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e4m3, loongsonasx, bf16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_(angulars, mxfp8e5m2, loongsonasx, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e5m2, loongsonasx, bf16, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e5m2, loongsonasx, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e5m2, loongsonasx, bf16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/1,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 || \
    NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 ||  \
    NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 ||     \
    NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_LOONGSONASX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_LOONGARCH64_LOONGSONASX_
#endif // NUMKONG_ARCH_LOONGARCH64_
#endif // NUMKONG_SPATIALS_LOONGSONASX_H
