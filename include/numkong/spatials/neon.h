/**
 *  @file include/numkong/spatials/neon.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for NEON.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_NEON_H
#define NUMKONG_SPATIALS_NEON_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEON_

#include "numkong/spatial/neon.h" // `nk_angular_through_f64_from_dot_neon_`
#include "numkong/dots/neon.h"    // `nk_dots_scales_stage_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2 || \
    NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_nvfp4_neon_, nk_dots_pack_nvfp4_neon_, nk_dots_tile_nvfp4_neon_,
                                    nk_dots_sumsq_nvfp4_neon_, nk_dots_recompute_nvfp4_neon_,
                                    nk_dots_scales_stage_neon_, nk_angular_f32x4_from_relative_neon_,
                                    nk_angular_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/64,
                                    /*dimensions_per_value=*/2, /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_nvfp4_neon_, nk_dots_pack_nvfp4_neon_,
                                       nk_dots_tile_nvfp4_neon_, nk_dots_sumsq_nvfp4_neon_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_nvfp4_neon_, nk_dots_pack_nvfp4_neon_,
                                    nk_dots_tile_nvfp4_neon_, nk_dots_sumsq_nvfp4_neon_, nk_dots_recompute_nvfp4_neon_,
                                    nk_dots_scales_stage_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                    nk_euclidean_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/64,
                                    /*dimensions_per_value=*/2, /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_nvfp4_neon_, nk_dots_pack_nvfp4_neon_,
                                       nk_dots_tile_nvfp4_neon_, nk_dots_sumsq_nvfp4_neon_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp4_neon_, nk_dots_pack_mxfp4_neon_, nk_dots_tile_mxfp4_neon_,
                                    nk_dots_sumsq_mxfp4_neon_, nk_dots_recompute_mxfp4_neon_,
                                    nk_dots_scales_stage_neon_, nk_angular_f32x4_from_relative_neon_,
                                    nk_angular_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp4_neon_, nk_dots_pack_mxfp4_neon_,
                                       nk_dots_tile_mxfp4_neon_, nk_dots_sumsq_mxfp4_neon_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/8)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp4_neon_, nk_dots_pack_mxfp4_neon_,
                                    nk_dots_tile_mxfp4_neon_, nk_dots_sumsq_mxfp4_neon_, nk_dots_recompute_mxfp4_neon_,
                                    nk_dots_scales_stage_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                    nk_euclidean_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                    /*normalized=*/1, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/2, /*register_rows=*/4, /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp4_neon_, nk_dots_pack_mxfp4_neon_,
                                       nk_dots_tile_mxfp4_neon_, nk_dots_sumsq_mxfp4_neon_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp8e4m3_neon_, nk_dots_pack_mxfp8e4m3_neon_,
                                    nk_dots_tile_mxfp8e4m3_neon_, nk_dots_sumsq_mxfp8e4m3_neon_,
                                    nk_dots_recompute_mxfp8e4m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp8e4m3_neon_, nk_dots_pack_mxfp8e4m3_neon_,
                                       nk_dots_tile_mxfp8e4m3_neon_, nk_dots_sumsq_mxfp8e4m3_neon_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp8e4m3_neon_, nk_dots_pack_mxfp8e4m3_neon_,
                                    nk_dots_tile_mxfp8e4m3_neon_, nk_dots_sumsq_mxfp8e4m3_neon_,
                                    nk_dots_recompute_mxfp8e4m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp8e4m3_neon_, nk_dots_pack_mxfp8e4m3_neon_,
                                       nk_dots_tile_mxfp8e4m3_neon_, nk_dots_sumsq_mxfp8e4m3_neon_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t,
                                       nk_f16_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp8e5m2_neon_, nk_dots_pack_mxfp8e5m2_neon_,
                                    nk_dots_tile_mxfp8e5m2_neon_, nk_dots_sumsq_mxfp8e5m2_neon_,
                                    nk_dots_recompute_mxfp8e5m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp8e5m2_neon_, nk_dots_pack_mxfp8e5m2_neon_,
                                       nk_dots_tile_mxfp8e5m2_neon_, nk_dots_sumsq_mxfp8e5m2_neon_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp8e5m2_neon_, nk_dots_pack_mxfp8e5m2_neon_,
                                    nk_dots_tile_mxfp8e5m2_neon_, nk_dots_sumsq_mxfp8e5m2_neon_,
                                    nk_dots_recompute_mxfp8e5m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp8e5m2_neon_, nk_dots_pack_mxfp8e5m2_neon_,
                                       nk_dots_tile_mxfp8e5m2_neon_, nk_dots_sumsq_mxfp8e5m2_neon_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t,
                                       nk_f16_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e2m3_neon_, nk_dots_pack_mxfp6e2m3_neon_,
                                    nk_dots_tile_mxfp6e2m3_neon_, nk_dots_sumsq_mxfp6e2m3_neon_,
                                    nk_dots_recompute_mxfp6e2m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e2m3_neon_, nk_dots_pack_mxfp6e2m3_neon_,
                                       nk_dots_tile_mxfp6e2m3_neon_, nk_dots_sumsq_mxfp6e2m3_neon_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/8)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e2m3_neon_, nk_dots_pack_mxfp6e2m3_neon_,
                                    nk_dots_tile_mxfp6e2m3_neon_, nk_dots_sumsq_mxfp6e2m3_neon_,
                                    nk_dots_recompute_mxfp6e2m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e2m3_neon_, nk_dots_pack_mxfp6e2m3_neon_,
                                       nk_dots_tile_mxfp6e2m3_neon_, nk_dots_sumsq_mxfp6e2m3_neon_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e3m2_neon_, nk_dots_pack_mxfp6e3m2_neon_,
                                    nk_dots_tile_mxfp6e3m2_neon_, nk_dots_sumsq_mxfp6e3m2_neon_,
                                    nk_dots_recompute_mxfp6e3m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e3m2_neon_, nk_dots_pack_mxfp6e3m2_neon_,
                                       nk_dots_tile_mxfp6e3m2_neon_, nk_dots_sumsq_mxfp6e3m2_neon_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e3m2_neon_, nk_dots_pack_mxfp6e3m2_neon_,
                                    nk_dots_tile_mxfp6e3m2_neon_, nk_dots_sumsq_mxfp6e3m2_neon_,
                                    nk_dots_recompute_mxfp6e3m2_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/2, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e3m2_neon_, nk_dots_pack_mxfp6e3m2_neon_,
                                       nk_dots_tile_mxfp6e3m2_neon_, nk_dots_sumsq_mxfp6e3m2_neon_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t,
                                       nk_i16_t, /*normalized=*/1,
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

#if NUMKONG_TARGET_NEON // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_NVFP4 || \
    NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2 || NUMKONG_DTYPE_MXFP6E2M3 ||     \
    NUMKONG_DTYPE_MXFP6E3M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif
#endif

#if NUMKONG_DTYPE_F32
nk_define_dots_normalized_entries_(angular, f32, neon, nk_f32_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f32_neon, nk_dots_symmetric_f32_neon,
                                   nk_angular_through_f64_from_dot_neon_, nk_dots_sumsq_f32_neon_, nk_load_b256_neon_,
                                   nk_partial_load_b64x4_neon_, nk_store_b256_neon_, nk_partial_store_b64x4_neon_)
nk_define_dots_normalized_entries_(euclidean, f32, neon, nk_f32_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f32_neon, nk_dots_symmetric_f32_neon,
                                   nk_euclidean_through_f64_from_dot_neon_, nk_dots_sumsq_f32_neon_, nk_load_b256_neon_,
                                   nk_partial_load_b64x4_neon_, nk_store_b256_neon_, nk_partial_store_b64x4_neon_)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_normalized_entries_(angular, bf16, neon, nk_bf16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_bf16_neon, nk_dots_symmetric_bf16_neon,
                                   nk_angular_through_f32_from_dot_neon_, nk_dots_sumsq_bf16_neon_, nk_load_b128_neon_,
                                   nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, bf16, neon, nk_bf16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_bf16_neon, nk_dots_symmetric_bf16_neon,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_sumsq_bf16_neon_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_normalized_entries_(angular, f16, neon, nk_f16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_f16_neon, nk_dots_symmetric_f16_neon,
                                   nk_angular_through_f32_from_dot_neon_, nk_dots_sumsq_f16_neon_, nk_load_b128_neon_,
                                   nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, f16, neon, nk_f16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_f16_neon, nk_dots_symmetric_f16_neon,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_sumsq_f16_neon_, nk_load_b128_neon_,
                                   nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_F64
nk_define_dots_normalized_entries_(angular, f64, neon, nk_f64_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f64_neon, nk_dots_symmetric_f64_neon,
                                   nk_angular_through_f64_from_dot_neon_, nk_dots_sumsq_f64_neon_, nk_load_b256_neon_,
                                   nk_partial_load_b64x4_neon_, nk_store_b256_neon_, nk_partial_store_b64x4_neon_)
nk_define_dots_normalized_entries_(euclidean, f64, neon, nk_f64_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f64_neon, nk_dots_symmetric_f64_neon,
                                   nk_euclidean_through_f64_from_dot_neon_, nk_dots_sumsq_f64_neon_, nk_load_b256_neon_,
                                   nk_partial_load_b64x4_neon_, nk_store_b256_neon_, nk_partial_store_b64x4_neon_)
#endif

#if NUMKONG_DTYPE_NVFP4
/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
nk_define_dots_entries_(angulars, nvfp4, neon, nk_f32_t, nk_angulars_packed_nvfp4_neon_,
                        nk_angulars_symmetric_nvfp4_neon_)
nk_define_dots_entries_(euclideans, nvfp4, neon, nk_f32_t, nk_euclideans_packed_nvfp4_neon_,
                        nk_euclideans_symmetric_nvfp4_neon_)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_(angulars, mxfp4, neon, nk_f32_t, nk_angulars_packed_mxfp4_neon_,
                        nk_angulars_symmetric_mxfp4_neon_)
nk_define_dots_entries_(euclideans, mxfp4, neon, nk_f32_t, nk_euclideans_packed_mxfp4_neon_,
                        nk_euclideans_symmetric_mxfp4_neon_)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_entries_(angulars, mxfp8e4m3, neon, nk_f32_t, nk_angulars_packed_mxfp8e4m3_neon_,
                        nk_angulars_symmetric_mxfp8e4m3_neon_)
nk_define_dots_entries_(euclideans, mxfp8e4m3, neon, nk_f32_t, nk_euclideans_packed_mxfp8e4m3_neon_,
                        nk_euclideans_symmetric_mxfp8e4m3_neon_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_entries_(angulars, mxfp8e5m2, neon, nk_f32_t, nk_angulars_packed_mxfp8e5m2_neon_,
                        nk_angulars_symmetric_mxfp8e5m2_neon_)
nk_define_dots_entries_(euclideans, mxfp8e5m2, neon, nk_f32_t, nk_euclideans_packed_mxfp8e5m2_neon_,
                        nk_euclideans_symmetric_mxfp8e5m2_neon_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_(angulars, mxfp6e2m3, neon, nk_f32_t, nk_angulars_packed_mxfp6e2m3_neon_,
                        nk_angulars_symmetric_mxfp6e2m3_neon_)
nk_define_dots_entries_(euclideans, mxfp6e2m3, neon, nk_f32_t, nk_euclideans_packed_mxfp6e2m3_neon_,
                        nk_euclideans_symmetric_mxfp6e2m3_neon_)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_entries_(angulars, mxfp6e3m2, neon, nk_f32_t, nk_angulars_packed_mxfp6e3m2_neon_,
                        nk_angulars_symmetric_mxfp6e3m2_neon_)
nk_define_dots_entries_(euclideans, mxfp6e3m2, neon, nk_f32_t, nk_euclideans_packed_mxfp6e3m2_neon_,
                        nk_euclideans_symmetric_mxfp6e3m2_neon_)
#endif

#if NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_NVFP4 || \
    NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2 || NUMKONG_DTYPE_MXFP6E2M3 ||     \
    NUMKONG_DTYPE_MXFP6E3M2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_NEON

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEON_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIALS_NEON_H
