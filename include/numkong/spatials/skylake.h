/**
 *  @file include/numkong/spatials/skylake.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for Skylake, AVX-512.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_SKYLAKE_H
#define NUMKONG_SPATIALS_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/spatial/skylake.h" // `nk_angular_f64x4_from_dot_skylake_`
#include "numkong/spatial/haswell.h" // `nk_angular_through_f32_from_dot_haswell_`
#include "numkong/dots/skylake.h"    // `nk_dots_reduce_sumsq_f64_skylake_`
#include "numkong/dots/serial.h"     // `nk_cross_scales_to_f32_serial_`, `nk_define_cross_normalized_packed_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || \
    NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_scaled_packed_tile_(angulars, nvfp4, skylake, u16, nk_dot_nvfp4x128_operand_skylake_t,
                                    nk_dot_nvfp4x128_state_skylake_t, nk_dot_scaled_nvfp4x128_init_skylake_,
                                    nk_load_scaled_nvfp4x128_skylake_, nk_dot_scaled_nvfp4x128_update_skylake_,
                                    nk_dot_scaled_nvfp4x128_reduce_skylake_, nk_angular_f32x4_from_prepared_haswell_,
                                    nk_cross_scaled_exact_wide_nvfp4_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, nvfp4, skylake, u16, nk_dot_nvfp4x128_operand_skylake_t,
                                    nk_dot_nvfp4x128_state_skylake_t, nk_dot_scaled_nvfp4x128_init_skylake_,
                                    nk_load_scaled_nvfp4x128_skylake_, nk_dot_scaled_nvfp4x128_update_skylake_,
                                    nk_dot_scaled_nvfp4x128_reduce_skylake_, nk_euclidean_f32x4_from_relative_skylake_,
                                    nk_cross_scaled_exact_wide_nvfp4_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_scaled_packed_tile_(angulars, mxfp4, skylake, u16, nk_dot_nvfp4x128_operand_skylake_t,
                                    nk_dot_nvfp4x128_state_skylake_t, nk_dot_scaled_mxfp4x128_init_skylake_,
                                    nk_load_scaled_mxfp4x128_skylake_, nk_dot_scaled_nvfp4x128_update_skylake_,
                                    nk_dot_scaled_mxfp4x128_reduce_skylake_, nk_angular_f32x4_from_prepared_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp4_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp4, skylake, u16, nk_dot_nvfp4x128_operand_skylake_t,
                                    nk_dot_nvfp4x128_state_skylake_t, nk_dot_scaled_mxfp4x128_init_skylake_,
                                    nk_load_scaled_mxfp4x128_skylake_, nk_dot_scaled_nvfp4x128_update_skylake_,
                                    nk_dot_scaled_mxfp4x128_reduce_skylake_, nk_euclidean_f32x4_from_relative_skylake_,
                                    nk_cross_scaled_exact_wide_mxfp4_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e2m3, skylake, i8, nk_dot_scaled_e2m3x64_operand_skylake_t,
                                    nk_dot_through_f32_state_skylake_t_, nk_dot_scaled_f32_init_skylake_,
                                    nk_load_scaled_mxfp6e2m3x64_skylake_, nk_dot_scaled_e2m3x64_update_skylake_,
                                    nk_dot_scaled_f32_reduce_skylake_, nk_angular_f32x4_from_prepared_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/64,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e2m3, skylake, i8, nk_dot_scaled_e2m3x64_operand_skylake_t,
                                    nk_dot_through_f32_state_skylake_t_, nk_dot_scaled_f32_init_skylake_,
                                    nk_load_scaled_mxfp6e2m3x64_skylake_, nk_dot_scaled_e2m3x64_update_skylake_,
                                    nk_dot_scaled_f32_reduce_skylake_, nk_euclidean_f32x4_from_relative_skylake_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/64,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e3m2, skylake, i16, nk_dot_scaled_e3m2x32_operand_skylake_t,
                                    nk_dot_through_f32_state_skylake_t_, nk_dot_scaled_f32_init_skylake_,
                                    nk_load_scaled_mxfp6e3m2x32_skylake_, nk_dot_scaled_e3m2x32_update_skylake_,
                                    nk_dot_scaled_f32_reduce_skylake_, nk_angular_f32x4_from_prepared_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e3m2, skylake, i16, nk_dot_scaled_e3m2x32_operand_skylake_t,
                                    nk_dot_through_f32_state_skylake_t_, nk_dot_scaled_f32_init_skylake_,
                                    nk_load_scaled_mxfp6e3m2x32_skylake_, nk_dot_scaled_e3m2x32_update_skylake_,
                                    nk_dot_scaled_f32_reduce_skylake_, nk_euclidean_f32x4_from_relative_skylake_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e4m3, skylake, f16, nk_dot_scaled_f32x32_operand_skylake_t,
                                    nk_dot_through_f32_state_skylake_t_, nk_dot_scaled_f32_init_skylake_,
                                    nk_load_scaled_f16x32_skylake_, nk_dot_scaled_f32x32_update_skylake_,
                                    nk_dot_scaled_f32_reduce_skylake_, nk_angular_f32x4_from_prepared_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e4m3, skylake, f16, nk_dot_scaled_f32x32_operand_skylake_t,
                                    nk_dot_through_f32_state_skylake_t_, nk_dot_scaled_f32_init_skylake_,
                                    nk_load_scaled_f16x32_skylake_, nk_dot_scaled_f32x32_update_skylake_,
                                    nk_dot_scaled_f32_reduce_skylake_, nk_euclidean_f32x4_from_relative_skylake_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e5m2, skylake, f16, nk_dot_scaled_f32x32_operand_skylake_t,
                                    nk_dot_through_f32_state_skylake_t_, nk_dot_scaled_f32_init_skylake_,
                                    nk_load_scaled_f16x32_skylake_, nk_dot_scaled_f32x32_update_skylake_,
                                    nk_dot_scaled_f32_reduce_skylake_, nk_angular_f32x4_from_prepared_haswell_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/1, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e5m2, skylake, f16, nk_dot_scaled_f32x32_operand_skylake_t,
                                    nk_dot_through_f32_state_skylake_t_, nk_dot_scaled_f32_init_skylake_,
                                    nk_load_scaled_f16x32_skylake_, nk_dot_scaled_f32x32_update_skylake_,
                                    nk_dot_scaled_f32_reduce_skylake_, nk_euclidean_f32x4_from_relative_skylake_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_serial_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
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

#if NUMKONG_TARGET_SKYLAKE // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 ||      \
    NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || \
    NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2 ||     \
    NUMKONG_DTYPE_E3M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif
#endif

#if NUMKONG_DTYPE_F64
nk_define_cross_normalized_packed_(angular, f64, skylake, f64, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f64_skylake, nk_angular_f64x4_from_dot_skylake_,
                                   nk_dots_reduce_sumsq_f64_skylake_, nk_load_b256_haswell_,
                                   nk_partial_load_b64x4_skylake_, nk_store_b256_haswell_,
                                   nk_partial_store_b64x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, f64, skylake, f64, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f64_skylake, nk_euclidean_f64x4_from_dot_skylake_,
                                   nk_dots_reduce_sumsq_f64_skylake_, nk_load_b256_haswell_,
                                   nk_partial_load_b64x4_skylake_, nk_store_b256_haswell_,
                                   nk_partial_store_b64x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, f64, skylake, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f64_skylake, nk_angular_f64x4_from_dot_skylake_,
                                      nk_dots_reduce_sumsq_f64_skylake_, nk_load_b256_haswell_,
                                      nk_partial_load_b64x4_skylake_, nk_store_b256_haswell_,
                                      nk_partial_store_b64x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f64, skylake, f64, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f64_skylake, nk_euclidean_f64x4_from_dot_skylake_,
                                      nk_dots_reduce_sumsq_f64_skylake_, nk_load_b256_haswell_,
                                      nk_partial_load_b64x4_skylake_, nk_store_b256_haswell_,
                                      nk_partial_store_b64x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_F32
nk_define_cross_normalized_packed_(angular, f32, skylake, f32, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f32_skylake, nk_angular_f64x4_from_dot_skylake_,
                                   nk_dots_reduce_sumsq_f32_skylake_, nk_load_b256_haswell_,
                                   nk_partial_load_b64x4_skylake_, nk_store_b256_haswell_,
                                   nk_partial_store_b64x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, f32, skylake, f32, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                   nk_dots_packed_f32_skylake, nk_euclidean_f64x4_from_dot_skylake_,
                                   nk_dots_reduce_sumsq_f32_skylake_, nk_load_b256_haswell_,
                                   nk_partial_load_b64x4_skylake_, nk_store_b256_haswell_,
                                   nk_partial_store_b64x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, f32, skylake, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f32_skylake, nk_angular_f64x4_from_dot_skylake_,
                                      nk_dots_reduce_sumsq_f32_skylake_, nk_load_b256_haswell_,
                                      nk_partial_load_b64x4_skylake_, nk_store_b256_haswell_,
                                      nk_partial_store_b64x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f32, skylake, f32, f64, /*norm_value_type=*/f64, f64, nk_b256_vec_t,
                                      nk_dots_symmetric_f32_skylake, nk_euclidean_f64x4_from_dot_skylake_,
                                      nk_dots_reduce_sumsq_f32_skylake_, nk_load_b256_haswell_,
                                      nk_partial_load_b64x4_skylake_, nk_store_b256_haswell_,
                                      nk_partial_store_b64x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_F16
nk_define_cross_normalized_packed_(angular, f16, skylake, f16, f32, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_f16_skylake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_f16_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, f16, skylake, f16, f32, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_f16_skylake, nk_euclidean_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_f16_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, f16, skylake, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_skylake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_f16_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f16, skylake, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_skylake, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_f16_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_cross_normalized_packed_(angular, bf16, skylake, bf16, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_bf16_skylake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_bf16_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, bf16, skylake, bf16, bf16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_bf16_skylake,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_bf16_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, bf16, skylake, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_skylake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_bf16_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, bf16, skylake, bf16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_bf16_skylake, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_bf16_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_normalized_packed_(angular, e4m3, skylake, e4m3, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_skylake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e4m3_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, e4m3, skylake, e4m3, f16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_skylake,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e4m3_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, e4m3, skylake, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_skylake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e4m3_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e4m3, skylake, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_skylake, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e4m3_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_normalized_packed_(angular, e5m2, skylake, e5m2, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_skylake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e5m2_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, e5m2, skylake, e5m2, f16, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_skylake,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e5m2_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, e5m2, skylake, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_skylake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e5m2_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e5m2, skylake, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_skylake, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e5m2_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_normalized_packed_(angular, e2m3, skylake, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_skylake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e2m3_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, e2m3, skylake, e2m3, e2m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m3_skylake,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e2m3_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, e2m3, skylake, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_skylake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m3_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e2m3, skylake, e2m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_skylake, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m3_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_normalized_packed_(angular, e2m1, skylake, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_skylake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_packed_(euclidean, e2m1, skylake, e2m1x2, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e2m1_skylake,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e2m1_serial_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_symmetric_(angular, e2m1, skylake, e2m1x2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_skylake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 2)
nk_define_cross_normalized_symmetric_(euclidean, e2m1, skylake, e2m1x2, f32, /*norm_value_type=*/f32, f32,
                                      nk_b128_vec_t, nk_dots_symmetric_e2m1_skylake,
                                      nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e2m1_serial_,
                                      nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 2)
#endif

/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
#if NUMKONG_DTYPE_NVFP4
nk_define_cross_scaled_packed_(angulars, nvfp4, skylake, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, nvfp4, skylake, u16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, nvfp4, skylake, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, nvfp4, skylake, u16, nk_euclidean_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_scaled_packed_(angulars, mxfp4, skylake, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp4, skylake, u16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp4, skylake, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp4, skylake, u16, nk_euclidean_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_(angulars, mxfp6e2m3, skylake, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e2m3, skylake, i8, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e2m3, skylake, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e2m3, skylake, i8, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/64,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_(angulars, mxfp6e3m2, skylake, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e3m2, skylake, i16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e3m2, skylake, i16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e3m2, skylake, i16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_(angulars, mxfp8e4m3, skylake, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e4m3, skylake, f16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e4m3, skylake, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e4m3, skylake, f16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_(angulars, mxfp8e5m2, skylake, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e5m2, skylake, f16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e5m2, skylake, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e5m2, skylake, f16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_normalized_packed_(angular, e3m2, skylake, e3m2, e3m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e3m2_skylake, nk_angular_through_f32_from_dot_haswell_,
                                   nk_dots_reduce_sumsq_e3m2_skylake_, nk_load_b128_haswell_,
                                   nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_packed_(euclidean, e3m2, skylake, e3m2, e3m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e3m2_skylake,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_reduce_sumsq_e3m2_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(angular, e3m2, skylake, e3m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e3m2_skylake, nk_angular_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e3m2_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e3m2, skylake, e3m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e3m2_skylake, nk_euclidean_through_f32_from_dot_haswell_,
                                      nk_dots_reduce_sumsq_e3m2_skylake_, nk_load_b128_haswell_,
                                      nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                      nk_partial_store_b32x4_skylake_, 1)
#endif

#if NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 ||      \
    NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || \
    NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2 ||     \
    NUMKONG_DTYPE_E3M2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_SKYLAKE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SKYLAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIALS_SKYLAKE_H
