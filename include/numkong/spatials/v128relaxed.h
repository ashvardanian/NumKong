/**
 *  @file include/numkong/spatials/v128relaxed.h
 *  @author Ash Vardanian
 *  @date March 5, 2026
 *  @brief Batched spatial distances for WASM Relaxed SIMD.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_V128RELAXED_H
#define NUMKONG_SPATIALS_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/spatial/v128relaxed.h" // `nk_dot_operand_nvfp4x128_v128relaxed_t`
#include "numkong/dots/v128relaxed.h"    // `nk_dot_state_scaled_f32_v128relaxed_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || \
    NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_scaled_packed_tile_(angulars, nvfp4, v128relaxed, u16, nk_dot_operand_nvfp4x128_v128relaxed_t,
                                    nk_dot_state_nvfp4x128_v128relaxed_t, nk_dot_scaled_nvfp4x128_init_v128relaxed_,
                                    nk_load_scaled_nvfp4x128_v128relaxed_, nk_dot_scaled_nvfp4x128_update_v128relaxed_,
                                    nk_dot_scaled_nvfp4x128_reduce_v128relaxed_,
                                    nk_angular_f32x4_from_prepared_v128relaxed_,
                                    nk_cross_scaled_exact_wide_nvfp4_v128relaxed_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)

nk_define_cross_scaled_packed_tile_(euclideans, nvfp4, v128relaxed, u16, nk_dot_operand_nvfp4x128_v128relaxed_t,
                                    nk_dot_state_nvfp4x128_v128relaxed_t, nk_dot_scaled_nvfp4x128_init_v128relaxed_,
                                    nk_load_scaled_nvfp4x128_v128relaxed_, nk_dot_scaled_nvfp4x128_update_v128relaxed_,
                                    nk_dot_scaled_nvfp4x128_reduce_v128relaxed_,
                                    nk_euclidean_f32x4_from_relative_v128relaxed_,
                                    nk_cross_scaled_exact_wide_nvfp4_v128relaxed_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_scaled_packed_tile_(angulars, mxfp4, v128relaxed, u16, nk_dot_operand_nvfp4x128_v128relaxed_t,
                                    nk_dot_state_nvfp4x128_v128relaxed_t, nk_dot_scaled_mxfp4x128_init_v128relaxed_,
                                    nk_load_scaled_mxfp4x128_v128relaxed_, nk_dot_scaled_nvfp4x128_update_v128relaxed_,
                                    nk_dot_scaled_mxfp4x128_reduce_v128relaxed_,
                                    nk_angular_f32x4_from_prepared_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp4_v128relaxed_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp4, v128relaxed, u16, nk_dot_operand_nvfp4x128_v128relaxed_t,
                                    nk_dot_state_nvfp4x128_v128relaxed_t, nk_dot_scaled_mxfp4x128_init_v128relaxed_,
                                    nk_load_scaled_mxfp4x128_v128relaxed_, nk_dot_scaled_nvfp4x128_update_v128relaxed_,
                                    nk_dot_scaled_mxfp4x128_reduce_v128relaxed_,
                                    nk_euclidean_f32x4_from_relative_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp4_v128relaxed_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e2m3, v128relaxed, i8, nk_dot_operand_scaled_e2m3x32_v128relaxed_t,
                                    nk_dot_state_scaled_f32_v128relaxed_t, nk_dot_scaled_f32_init_v128relaxed_,
                                    nk_load_scaled_mxfp6e2m3x32_v128relaxed_, nk_dot_scaled_e2m3x32_update_v128relaxed_,
                                    nk_dot_scaled_f32_reduce_v128relaxed_, nk_angular_f32x4_from_prepared_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_v128relaxed_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e2m3, v128relaxed, i8, nk_dot_operand_scaled_e2m3x32_v128relaxed_t,
                                    nk_dot_state_scaled_f32_v128relaxed_t, nk_dot_scaled_f32_init_v128relaxed_,
                                    nk_load_scaled_mxfp6e2m3x32_v128relaxed_, nk_dot_scaled_e2m3x32_update_v128relaxed_,
                                    nk_dot_scaled_f32_reduce_v128relaxed_,
                                    nk_euclidean_f32x4_from_relative_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_v128relaxed_,
                                    nk_euclidean_from_wide_f32_serial_, nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e3m2, v128relaxed, i16, nk_dot_operand_scaled_e3m2x32_v128relaxed_t,
                                    nk_dot_state_scaled_f32_v128relaxed_t, nk_dot_scaled_f32_init_v128relaxed_,
                                    nk_load_scaled_mxfp6e3m2x32_v128relaxed_, nk_dot_scaled_e3m2x32_update_v128relaxed_,
                                    nk_dot_scaled_f32_reduce_v128relaxed_, nk_angular_f32x4_from_prepared_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_v128relaxed_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e3m2, v128relaxed, i16,
                                    nk_dot_operand_scaled_e3m2x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                    nk_dot_scaled_f32_init_v128relaxed_, nk_load_scaled_mxfp6e3m2x32_v128relaxed_,
                                    nk_dot_scaled_e3m2x32_update_v128relaxed_, nk_dot_scaled_f32_reduce_v128relaxed_,
                                    nk_euclidean_f32x4_from_relative_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_v128relaxed_,
                                    nk_euclidean_from_wide_f32_serial_, nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e4m3, v128relaxed, bf16, nk_dot_operand_scaled_f32x32_v128relaxed_t,
                                    nk_dot_state_scaled_f32_v128relaxed_t, nk_dot_scaled_f32_init_v128relaxed_,
                                    nk_load_scaled_bf16x32_v128relaxed_, nk_dot_scaled_f32x32_update_v128relaxed_,
                                    nk_dot_scaled_f32_reduce_v128relaxed_, nk_angular_f32x4_from_prepared_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_v128relaxed_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e4m3, v128relaxed, bf16,
                                    nk_dot_operand_scaled_f32x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                    nk_dot_scaled_f32_init_v128relaxed_, nk_load_scaled_bf16x32_v128relaxed_,
                                    nk_dot_scaled_f32x32_update_v128relaxed_, nk_dot_scaled_f32_reduce_v128relaxed_,
                                    nk_euclidean_f32x4_from_relative_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_v128relaxed_,
                                    nk_euclidean_from_wide_f32_serial_, nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e5m2, v128relaxed, bf16, nk_dot_operand_scaled_f32x32_v128relaxed_t,
                                    nk_dot_state_scaled_f32_v128relaxed_t, nk_dot_scaled_f32_init_v128relaxed_,
                                    nk_load_scaled_bf16x32_v128relaxed_, nk_dot_scaled_f32x32_update_v128relaxed_,
                                    nk_dot_scaled_f32_reduce_v128relaxed_, nk_angular_f32x4_from_prepared_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_v128relaxed_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e5m2, v128relaxed, bf16,
                                    nk_dot_operand_scaled_f32x32_v128relaxed_t, nk_dot_state_scaled_f32_v128relaxed_t,
                                    nk_dot_scaled_f32_init_v128relaxed_, nk_load_scaled_bf16x32_v128relaxed_,
                                    nk_dot_scaled_f32x32_update_v128relaxed_, nk_dot_scaled_f32_reduce_v128relaxed_,
                                    nk_euclidean_f32x4_from_relative_v128relaxed_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_v128relaxed_,
                                    nk_euclidean_from_wide_f32_serial_, nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_V128RELAXED // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 ||  \
    NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 ||   \
    NUMKONG_DTYPE_I4 || NUMKONG_DTYPE_U4 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || \
    NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif
#endif

#if NUMKONG_DTYPE_I8
nk_define_cross_normalized_packed_(angular, i8, v128relaxed, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_v128relaxed, nk_angular_through_i32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_i8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, i8, v128relaxed, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_v128relaxed, nk_angular_through_i32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_i8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, i8, v128relaxed, i8, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_i8_v128relaxed, nk_euclidean_through_i32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_i8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, i8, v128relaxed, i8, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i8_v128relaxed, nk_euclidean_through_i32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_i8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_normalized_packed_(angular, u8, v128relaxed, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_v128relaxed, nk_angular_through_u32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_u8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, u8, v128relaxed, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_v128relaxed, nk_angular_through_u32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_u8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, u8, v128relaxed, u8, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                   nk_dots_packed_u8_v128relaxed, nk_euclidean_through_u32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_u8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, u8, v128relaxed, u8, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u8_v128relaxed, nk_euclidean_through_u32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_u8_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                      nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_I4
nk_define_cross_normalized_packed_(angular, i4, v128relaxed, i4x2, i4x2, i32, /*norm_value_type=*/u32, f32,
                                   nk_b128_vec_t, nk_dots_packed_i4_v128relaxed, nk_angular_through_i32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_i4_serial_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(angular, i4, v128relaxed, i4x2, i32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_i4_v128relaxed, nk_angular_through_i32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_i4_serial_, nk_load_b128_v128_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_packed_(euclidean, i4, v128relaxed, i4x2, i4x2, i32, /*norm_value_type=*/u32, f32,
                                   nk_b128_vec_t, nk_dots_packed_i4_v128relaxed,
                                   nk_euclidean_through_i32_from_dot_v128_, nk_dots_reduce_sumsq_i4_serial_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(euclidean, i4, v128relaxed, i4x2, i32, /*norm_value_type=*/u32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_i4_v128relaxed,
                                      nk_euclidean_through_i32_from_dot_v128_, nk_dots_reduce_sumsq_i4_serial_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 2)
#endif

#if NUMKONG_DTYPE_U4
nk_define_cross_normalized_packed_(angular, u4, v128relaxed, u4x2, u4x2, u32, /*norm_value_type=*/u32, f32,
                                   nk_b128_vec_t, nk_dots_packed_u4_v128relaxed, nk_angular_through_u32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_u4_serial_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                   nk_store_b128_v128_, nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(angular, u4, v128relaxed, u4x2, u32, /*norm_value_type=*/u32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_u4_v128relaxed, nk_angular_through_u32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_u4_serial_, nk_load_b128_v128_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_packed_(euclidean, u4, v128relaxed, u4x2, u4x2, u32, /*norm_value_type=*/u32, f32,
                                   nk_b128_vec_t, nk_dots_packed_u4_v128relaxed,
                                   nk_euclidean_through_u32_from_dot_v128_, nk_dots_reduce_sumsq_u4_serial_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(euclidean, u4, v128relaxed, u4x2, u32, /*norm_value_type=*/u32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_u4_v128relaxed,
                                      nk_euclidean_through_u32_from_dot_v128_, nk_dots_reduce_sumsq_u4_serial_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 2)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_normalized_packed_(angular, e2m3, v128relaxed, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_v128relaxed,
                                   nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e2m3_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, e2m3, v128relaxed, e2m3, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m3_v128relaxed,
                                      nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e2m3_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, e2m3, v128relaxed, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_v128relaxed,
                                   nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e2m3_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e2m3, v128relaxed, e2m3, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m3_v128relaxed,
                                      nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e2m3_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_normalized_packed_(angular, e2m1, v128relaxed, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_v128relaxed,
                                   nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e2m1_serial_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(angular, e2m1, v128relaxed, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m1_v128relaxed,
                                      nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e2m1_serial_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_packed_(euclidean, e2m1, v128relaxed, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_v128relaxed,
                                   nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e2m1_serial_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 2)
nk_define_cross_normalized_symmetric_(euclidean, e2m1, v128relaxed, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m1_v128relaxed,
                                      nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e2m1_serial_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 2)
#endif

/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
#if NUMKONG_DTYPE_NVFP4
nk_define_cross_scaled_packed_(angulars, nvfp4, v128relaxed, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, nvfp4, v128relaxed, u16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/4, /*register_columns=*/8)
nk_define_cross_scaled_packed_(euclideans, nvfp4, v128relaxed, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, nvfp4, v128relaxed, u16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                  /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_scaled_packed_(angulars, mxfp4, v128relaxed, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp4, v128relaxed, u16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/4, /*register_columns=*/8)
nk_define_cross_scaled_packed_(euclideans, mxfp4, v128relaxed, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp4, v128relaxed, u16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                  /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_(angulars, mxfp6e2m3, v128relaxed, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e2m3, v128relaxed, i8, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
nk_define_cross_scaled_packed_(euclideans, mxfp6e2m3, v128relaxed, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e2m3, v128relaxed, i8, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_(angulars, mxfp6e3m2, v128relaxed, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e3m2, v128relaxed, i16, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
nk_define_cross_scaled_packed_(euclideans, mxfp6e3m2, v128relaxed, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e3m2, v128relaxed, i16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_(angulars, mxfp8e4m3, v128relaxed, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e4m3, v128relaxed, bf16, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
nk_define_cross_scaled_packed_(euclideans, mxfp8e4m3, v128relaxed, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e4m3, v128relaxed, bf16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_(angulars, mxfp8e5m2, v128relaxed, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e5m2, v128relaxed, bf16, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
nk_define_cross_scaled_packed_(euclideans, mxfp8e5m2, v128relaxed, bf16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e5m2, v128relaxed, bf16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                  /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_normalized_packed_(angular, e3m2, v128relaxed, e3m2, i16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e3m2_v128relaxed,
                                   nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e3m2_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, e3m2, v128relaxed, e3m2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e3m2_v128relaxed,
                                      nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e3m2_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, e3m2, v128relaxed, e3m2, i16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e3m2_v128relaxed,
                                   nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e3m2_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e3m2, v128relaxed, e3m2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e3m2_v128relaxed,
                                      nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e3m2_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_normalized_packed_(angular, e4m3, v128relaxed, e4m3, f32, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_v128relaxed,
                                   nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e4m3_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, e4m3, v128relaxed, e4m3, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e4m3_v128relaxed,
                                      nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e4m3_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, e4m3, v128relaxed, e4m3, f32, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_v128relaxed,
                                   nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e4m3_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e4m3, v128relaxed, e4m3, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e4m3_v128relaxed,
                                      nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e4m3_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_normalized_packed_(angular, e5m2, v128relaxed, e5m2, f32, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_v128relaxed,
                                   nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e5m2_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, e5m2, v128relaxed, e5m2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e5m2_v128relaxed,
                                      nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e5m2_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, e5m2, v128relaxed, e5m2, f32, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_v128relaxed,
                                   nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e5m2_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e5m2, v128relaxed, e5m2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e5m2_v128relaxed,
                                      nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_e5m2_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_cross_normalized_packed_(angular, bf16, v128relaxed, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_v128relaxed,
                                   nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_bf16_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, bf16, v128relaxed, bf16, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_bf16_v128relaxed,
                                      nk_angular_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_bf16_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, bf16, v128relaxed, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_v128relaxed,
                                   nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_bf16_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, bf16, v128relaxed, bf16, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_bf16_v128relaxed,
                                      nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_bf16_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_F16
nk_define_cross_normalized_packed_(angular, f16, v128relaxed, f16, f32, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_f16_v128relaxed, nk_angular_through_f32_from_dot_v128_,
                                   nk_dots_reduce_sumsq_f16_v128relaxed_, nk_load_b128_v128_,
                                   nk_partial_load_b32x4_serial_, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                                   1)
nk_define_cross_normalized_symmetric_(angular, f16, v128relaxed, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_v128relaxed, nk_angular_through_f32_from_dot_v128_,
                                      nk_dots_reduce_sumsq_f16_v128relaxed_, nk_load_b128_v128_,
                                      nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, f16, v128relaxed, f16, f32, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_f16_v128relaxed,
                                   nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_f16_v128relaxed_,
                                   nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                   nk_partial_store_b32x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f16, v128relaxed, f16, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_f16_v128relaxed,
                                      nk_euclidean_through_f32_from_dot_v128_, nk_dots_reduce_sumsq_f16_v128relaxed_,
                                      nk_load_b128_v128_, nk_partial_load_b32x4_serial_, nk_store_b128_v128_,
                                      nk_partial_store_b32x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_F32
nk_define_cross_normalized_packed_(angular, f32, v128relaxed, f32, f32, f64, /*norm_value_type=*/f64, f64,
                                   nk_b256_vec_t, nk_dots_packed_f32_v128relaxed,
                                   nk_angular_through_f64_from_dot_serial_, nk_dots_reduce_sumsq_f32_v128relaxed_,
                                   nk_load_b256_v128_, nk_partial_load_b64x4_serial_, nk_store_b256_v128_,
                                   nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, f32, v128relaxed, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f32_v128relaxed, nk_angular_through_f64_from_dot_serial_,
                                      nk_dots_reduce_sumsq_f32_v128relaxed_, nk_load_b256_v128_,
                                      nk_partial_load_b64x4_serial_, nk_store_b256_v128_,
                                      nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, f32, v128relaxed, f32, f32, f64, /*norm_value_type=*/f64, f64,
                                   nk_b256_vec_t, nk_dots_packed_f32_v128relaxed,
                                   nk_euclidean_through_f64_from_dot_serial_, nk_dots_reduce_sumsq_f32_v128relaxed_,
                                   nk_load_b256_v128_, nk_partial_load_b64x4_serial_, nk_store_b256_v128_,
                                   nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f32, v128relaxed, f32, f64, /*norm_value_type=*/f64, f64,
                                      nk_b256_vec_t, nk_dots_symmetric_f32_v128relaxed,
                                      nk_euclidean_through_f64_from_dot_serial_, nk_dots_reduce_sumsq_f32_v128relaxed_,
                                      nk_load_b256_v128_, nk_partial_load_b64x4_serial_, nk_store_b256_v128_,
                                      nk_partial_store_b64x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_F64
nk_define_cross_normalized_packed_(angular, f64, v128relaxed, f64, f64, f64, /*norm_value_type=*/f64, f64,
                                   nk_b256_vec_t, nk_dots_packed_f64_v128relaxed,
                                   nk_angular_through_f64_from_dot_serial_, nk_dots_reduce_sumsq_f64_v128relaxed_,
                                   nk_load_b256_v128_, nk_partial_load_b64x4_serial_, nk_store_b256_v128_,
                                   nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(angular, f64, v128relaxed, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f64_v128relaxed, nk_angular_through_f64_from_dot_serial_,
                                      nk_dots_reduce_sumsq_f64_v128relaxed_, nk_load_b256_v128_,
                                      nk_partial_load_b64x4_serial_, nk_store_b256_v128_,
                                      nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_packed_(euclidean, f64, v128relaxed, f64, f64, f64, /*norm_value_type=*/f64, f64,
                                   nk_b256_vec_t, nk_dots_packed_f64_v128relaxed,
                                   nk_euclidean_through_f64_from_dot_serial_, nk_dots_reduce_sumsq_f64_v128relaxed_,
                                   nk_load_b256_v128_, nk_partial_load_b64x4_serial_, nk_store_b256_v128_,
                                   nk_partial_store_b64x4_serial_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f64, v128relaxed, f64, f64, /*norm_value_type=*/f64, f64,
                                      nk_b256_vec_t, nk_dots_symmetric_f64_v128relaxed,
                                      nk_euclidean_through_f64_from_dot_serial_, nk_dots_reduce_sumsq_f64_v128relaxed_,
                                      nk_load_b256_v128_, nk_partial_load_b64x4_serial_, nk_store_b256_v128_,
                                      nk_partial_store_b64x4_serial_, 1)
#endif

#if NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 ||  \
    NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 ||   \
    NUMKONG_DTYPE_I4 || NUMKONG_DTYPE_U4 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || \
    NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_SPATIALS_V128RELAXED_H
