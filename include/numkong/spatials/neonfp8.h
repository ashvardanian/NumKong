/**
 *  @file include/numkong/spatials/neonfp8.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated batched spatial distances for NEON FP8DOT4.
 *
 *  @sa c/numkong/spatials.h
 *
 *  Uses FDOT (FEAT_FP8DOT4) for native FP8 dot products, then derives angular and Euclidean
 *  distances via the batched dots/ infrastructure.
 */
#ifndef NUMKONG_SPATIALS_NEONFP8_H
#define NUMKONG_SPATIALS_NEONFP8_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONFP8_

#include "numkong/dots/neonfp8.h" // `nk_dot_scaled_e4m3x32_operand_neonfp8_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2 || NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd+fp8dot4"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd+fp8dot4")
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e4m3, neonfp8, e4m3, nk_dot_scaled_e4m3x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e4m3x32_neonfp8_, nk_dot_scaled_e4m3x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_angular_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_neonfp8_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e4m3, neonfp8, e4m3, nk_dot_scaled_e4m3x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e4m3x32_neonfp8_, nk_dot_scaled_e4m3x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_euclidean_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_neonfp8_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e5m2, neonfp8, e5m2, nk_dot_scaled_e5m2x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e5m2x32_neonfp8_, nk_dot_scaled_e5m2x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_angular_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_neonfp8_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e5m2, neonfp8, e5m2, nk_dot_scaled_e5m2x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e5m2x32_neonfp8_, nk_dot_scaled_e5m2x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_euclidean_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_neonfp8_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e2m3, neonfp8, e4m3, nk_dot_scaled_e4m3x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e4m3x32_neonfp8_, nk_dot_scaled_e4m3x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_angular_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_neonfp8_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e2m3, neonfp8, e4m3, nk_dot_scaled_e4m3x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e4m3x32_neonfp8_, nk_dot_scaled_e4m3x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_euclidean_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_neonfp8_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp6e3m2, neonfp8, e5m2, nk_dot_scaled_e5m2x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e5m2x32_neonfp8_, nk_dot_scaled_e5m2x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_angular_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_neonfp8_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp6e3m2, neonfp8, e5m2, nk_dot_scaled_e5m2x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e5m2x32_neonfp8_, nk_dot_scaled_e5m2x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_euclidean_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_neonfp8_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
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

#if NUMKONG_TARGET_NEONFP8 // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M1 || \
    NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd+fp8dot4"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd+fp8dot4")
#endif
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_normalized_packed_(angular, e4m3, neonfp8, e4m3, e4m3, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e4m3_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_packed_(euclidean, e4m3, neonfp8, e4m3, e4m3, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e4m3_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(angular, e4m3, neonfp8, e4m3, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e4m3_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e4m3, neonfp8, e4m3, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e4m3_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_normalized_packed_(angular, e5m2, neonfp8, e5m2, e5m2, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e5m2_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_packed_(euclidean, e5m2, neonfp8, e5m2, e5m2, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e5m2_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(angular, e5m2, neonfp8, e5m2, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e5m2_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e5m2, neonfp8, e5m2, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e5m2_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_normalized_packed_(angular, e2m3, neonfp8, e2m3, e2m3, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e2m3_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_packed_(euclidean, e2m3, neonfp8, e2m3, e2m3, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e2m3_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(angular, e2m3, neonfp8, e2m3, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e2m3_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e2m3, neonfp8, e2m3, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m3_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e2m3_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_normalized_packed_(angular, e2m1, neonfp8, e2m1x2, e2m1x2, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m1_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 2)
nk_define_cross_normalized_packed_(euclidean, e2m1, neonfp8, e2m1x2, e2m1x2, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e2m1_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 2)
nk_define_cross_normalized_symmetric_(angular, e2m1, neonfp8, e2m1x2, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_neon_,
                                      nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 2)
nk_define_cross_normalized_symmetric_(euclidean, e2m1, neonfp8, e2m1x2, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e2m1_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e2m1_serial_, nk_load_b128_neon_,
                                      nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 2)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_normalized_packed_(angular, e3m2, neonfp8, e3m2, e3m2, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e3m2_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e3m2_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_packed_(euclidean, e3m2, neonfp8, e3m2, e3m2, f32, f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e3m2_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e3m2_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(angular, e3m2, neonfp8, e3m2, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e3m2_neonfp8, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e3m2_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e3m2, neonfp8, e3m2, f32, f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e3m2_neonfp8, nk_euclidean_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e3m2_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
#endif

/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_(angulars, mxfp8e4m3, neonfp8, e4m3, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e4m3, neonfp8, e4m3, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e4m3, neonfp8, e4m3, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e4m3, neonfp8, e4m3, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_(angulars, mxfp8e5m2, neonfp8, e5m2, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e5m2, neonfp8, e5m2, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e5m2, neonfp8, e5m2, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e5m2, neonfp8, e5m2, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_packed_(angulars, mxfp6e2m3, neonfp8, e4m3, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e2m3, neonfp8, e4m3, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e2m3, neonfp8, e4m3, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e2m3, neonfp8, e4m3, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_packed_(angulars, mxfp6e3m2, neonfp8, e5m2, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp6e3m2, neonfp8, e5m2, nk_angular_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp6e3m2, neonfp8, e5m2, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp6e3m2, neonfp8, e5m2, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M1 || \
    NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_NEONFP8

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONFP8_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIALS_NEONFP8_H
