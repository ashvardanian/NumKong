/**
 *  @file include/numkong/spatials/neonfhm.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for NEON FHMA.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_NEONFHM_H
#define NUMKONG_SPATIALS_NEONFHM_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONFHM_

#include "numkong/spatial/neon.h" // `nk_angular_through_f32_from_dot_neon_`
#include "numkong/dots/neonfhm.h" // `nk_dots_reduce_sumsq_e4m3_neonfhm_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16+fp16fml"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16+fp16fml")
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e4m3, neonfhm, f16, nk_dot_scaled_f16x32_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_f16x32_neon_, nk_dot_scaled_f16x32_update_neonfhm,
                                    nk_dot_scaled_f32_finalize_neon, nk_angular_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e4m3, neonfhm, f16, nk_dot_scaled_f16x32_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_f16x32_neon_, nk_dot_scaled_f16x32_update_neonfhm,
                                    nk_dot_scaled_f32_finalize_neon, nk_euclidean_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_tile_(angulars, mxfp8e5m2, neonfhm, f16, nk_dot_scaled_f16x32_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_f16x32_neon_, nk_dot_scaled_f16x32_update_neonfhm,
                                    nk_dot_scaled_f32_finalize_neon, nk_angular_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)

nk_define_cross_scaled_packed_tile_(euclideans, mxfp8e5m2, neonfhm, f16, nk_dot_scaled_f16x32_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_f16x32_neon_, nk_dot_scaled_f16x32_update_neonfhm,
                                    nk_dot_scaled_f32_finalize_neon, nk_euclidean_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_, /*normalized=*/1,
                                    /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_NEONFHM // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16+fp16fml"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16+fp16fml")
#endif
#endif

#if NUMKONG_DTYPE_F16
nk_define_cross_normalized_packed_(angular, f16, neonfhm, f16, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_f16_neonfhm, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_f16_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_packed_(euclidean, f16, neonfhm, f16, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_f16_neonfhm, nk_euclidean_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_f16_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(angular, f16, neonfhm, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_neonfhm, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_f16_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(euclidean, f16, neonfhm, f16, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_f16_neonfhm, nk_euclidean_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_f16_neon_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                      nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_normalized_packed_(angular, e4m3, neonfhm, e4m3, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_neonfhm, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e4m3_neonfhm_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_packed_(euclidean, e4m3, neonfhm, e4m3, e4m3, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e4m3_neonfhm, nk_euclidean_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e4m3_neonfhm_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(angular, e4m3, neonfhm, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_neonfhm, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e4m3_neonfhm_, nk_load_b128_neon_,
                                      nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e4m3, neonfhm, e4m3, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e4m3_neonfhm, nk_euclidean_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e4m3_neonfhm_, nk_load_b128_neon_,
                                      nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_normalized_packed_(angular, e5m2, neonfhm, e5m2, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_neonfhm, nk_angular_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e5m2_neonfhm_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_packed_(euclidean, e5m2, neonfhm, e5m2, e5m2, f32, /*norm_value_type=*/f32, f32,
                                   nk_b128_vec_t, nk_dots_packed_e5m2_neonfhm, nk_euclidean_through_f32_from_dot_neon_,
                                   nk_dots_reduce_sumsq_e5m2_neonfhm_, nk_load_b128_neon_, nk_partial_load_b32x4_neon_,
                                   nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(angular, e5m2, neonfhm, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_neonfhm, nk_angular_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e5m2_neonfhm_, nk_load_b128_neon_,
                                      nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
nk_define_cross_normalized_symmetric_(euclidean, e5m2, neonfhm, e5m2, f32, /*norm_value_type=*/f32, f32, nk_b128_vec_t,
                                      nk_dots_symmetric_e5m2_neonfhm, nk_euclidean_through_f32_from_dot_neon_,
                                      nk_dots_reduce_sumsq_e5m2_neonfhm_, nk_load_b128_neon_,
                                      nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 1)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
nk_define_cross_scaled_packed_(angulars, mxfp8e4m3, neonfhm, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e4m3, neonfhm, f16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e4m3, neonfhm, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e4m3, neonfhm, f16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_packed_(angulars, mxfp8e5m2, neonfhm, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(angulars, mxfp8e5m2, neonfhm, f16, nk_angular_from_wide_f32_serial_, /*normalized=*/1,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
nk_define_cross_scaled_packed_(euclideans, mxfp8e5m2, neonfhm, f16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(euclideans, mxfp8e5m2, neonfhm, f16, nk_euclidean_from_wide_f32_serial_,
                                  /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                  /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_NEONFHM

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONFHM_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIALS_NEONFHM_H
