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
#include "numkong/dots/neonfhm.h" // `nk_dots_sumsq_e4m3_neonfhm_`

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
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp8e4m3_neonfhm_, nk_dots_pack_mxfp8e4m3_neonfhm_,
                                    nk_dots_tile_mxfp8e4m3_neonfhm_, nk_dots_sumsq_mxfp8e4m3_neonfhm_,
                                    nk_dots_recompute_mxfp8e4m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp8e4m3_neonfhm_, nk_dots_pack_mxfp8e4m3_neonfhm_,
                                       nk_dots_tile_mxfp8e4m3_neonfhm_, nk_dots_sumsq_mxfp8e4m3_neonfhm_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp8e4m3_neonfhm_, nk_dots_pack_mxfp8e4m3_neonfhm_,
                                    nk_dots_tile_mxfp8e4m3_neonfhm_, nk_dots_sumsq_mxfp8e4m3_neonfhm_,
                                    nk_dots_recompute_mxfp8e4m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp8e4m3_neonfhm_, nk_dots_pack_mxfp8e4m3_neonfhm_,
                                       nk_dots_tile_mxfp8e4m3_neonfhm_, nk_dots_sumsq_mxfp8e4m3_neonfhm_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t,
                                       nk_f16_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp8e5m2_neonfhm_, nk_dots_pack_mxfp8e5m2_neonfhm_,
                                    nk_dots_tile_mxfp8e5m2_neonfhm_, nk_dots_sumsq_mxfp8e5m2_neonfhm_,
                                    nk_dots_recompute_mxfp8e5m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp8e5m2_neonfhm_, nk_dots_pack_mxfp8e5m2_neonfhm_,
                                       nk_dots_tile_mxfp8e5m2_neonfhm_, nk_dots_sumsq_mxfp8e5m2_neonfhm_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp8e5m2_neonfhm_, nk_dots_pack_mxfp8e5m2_neonfhm_,
                                    nk_dots_tile_mxfp8e5m2_neonfhm_, nk_dots_sumsq_mxfp8e5m2_neonfhm_,
                                    nk_dots_recompute_mxfp8e5m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp8e5m2_neonfhm_, nk_dots_pack_mxfp8e5m2_neonfhm_,
                                       nk_dots_tile_mxfp8e5m2_neonfhm_, nk_dots_sumsq_mxfp8e5m2_neonfhm_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t,
                                       nk_f16_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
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
nk_define_dots_normalized_entries_(angular, f16, neonfhm, nk_f16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_f16_neonfhm, nk_dots_symmetric_f16_neonfhm,
                                   nk_angular_through_f32_from_dot_neon_, nk_dots_sumsq_f16_neon_, nk_load_b128_neon_,
                                   nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, f16, neonfhm, nk_f16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_f16_neonfhm, nk_dots_symmetric_f16_neonfhm,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_sumsq_f16_neon_, nk_load_b128_neon_,
                                   nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_normalized_entries_(angular, e4m3, neonfhm, nk_e4m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_neonfhm, nk_dots_symmetric_e4m3_neonfhm,
                                   nk_angular_through_f32_from_dot_neon_, nk_dots_sumsq_e4m3_neonfhm_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, e4m3, neonfhm, nk_e4m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_neonfhm, nk_dots_symmetric_e4m3_neonfhm,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_sumsq_e4m3_neonfhm_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_normalized_entries_(angular, e5m2, neonfhm, nk_e5m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_neonfhm, nk_dots_symmetric_e5m2_neonfhm,
                                   nk_angular_through_f32_from_dot_neon_, nk_dots_sumsq_e5m2_neonfhm_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, e5m2, neonfhm, nk_e5m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_neonfhm, nk_dots_symmetric_e5m2_neonfhm,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_sumsq_e5m2_neonfhm_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
nk_define_dots_entries_(angulars, mxfp8e4m3, neonfhm, nk_f32_t, nk_angulars_packed_mxfp8e4m3_neonfhm_,
                        nk_angulars_symmetric_mxfp8e4m3_neonfhm_)
nk_define_dots_entries_(euclideans, mxfp8e4m3, neonfhm, nk_f32_t, nk_euclideans_packed_mxfp8e4m3_neonfhm_,
                        nk_euclideans_symmetric_mxfp8e4m3_neonfhm_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_entries_(angulars, mxfp8e5m2, neonfhm, nk_f32_t, nk_angulars_packed_mxfp8e5m2_neonfhm_,
                        nk_angulars_symmetric_mxfp8e5m2_neonfhm_)
nk_define_dots_entries_(euclideans, mxfp8e5m2, neonfhm, nk_f32_t, nk_euclideans_packed_mxfp8e5m2_neonfhm_,
                        nk_euclideans_symmetric_mxfp8e5m2_neonfhm_)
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
