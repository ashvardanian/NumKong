/**
 *  @file include/numkong/spatials/powervsx.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief Batched spatial distances for Power VSX.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_POWERVSX_H
#define NUMKONG_SPATIALS_POWERVSX_H

#if NUMKONG_ARCH_PPC64_
#if NUMKONG_ARCH_PPC64_POWERVSX_

#include "numkong/spatial/powervsx.h" // `nk_angular_through_f64_from_dot_powervsx_`
#include "numkong/dots/powervsx.h"    // `nk_dot_state_scaled_f32_powervsx_t`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || \
    NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_nvfp4_powervsx_, nk_dots_pack_nvfp4_powervsx_,
                                    nk_dots_tile_nvfp4_powervsx_, nk_dots_sumsq_nvfp4_powervsx_,
                                    nk_dots_recompute_nvfp4_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_powervsx_, nk_angular_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_nvfp4_powervsx_, nk_dots_pack_nvfp4_powervsx_,
                                       nk_dots_tile_nvfp4_powervsx_, nk_dots_sumsq_nvfp4_powervsx_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_powervsx_,
                                       nk_angular_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/1,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_nvfp4_powervsx_, nk_dots_pack_nvfp4_powervsx_,
                                    nk_dots_tile_nvfp4_powervsx_, nk_dots_sumsq_nvfp4_powervsx_,
                                    nk_dots_recompute_nvfp4_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_powervsx_, nk_euclidean_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_nvfp4_powervsx_, nk_dots_pack_nvfp4_powervsx_,
                                       nk_dots_tile_nvfp4_powervsx_, nk_dots_sumsq_nvfp4_powervsx_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_powervsx_,
                                       nk_euclidean_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp4_powervsx_, nk_dots_pack_mxfp4_powervsx_,
                                    nk_dots_tile_mxfp4_powervsx_, nk_dots_sumsq_mxfp4_powervsx_,
                                    nk_dots_recompute_mxfp4_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_powervsx_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp4_powervsx_, nk_dots_pack_mxfp4_powervsx_,
                                       nk_dots_tile_mxfp4_powervsx_, nk_dots_sumsq_mxfp4_powervsx_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_powervsx_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/1,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp4_powervsx_, nk_dots_pack_mxfp4_powervsx_,
                                    nk_dots_tile_mxfp4_powervsx_, nk_dots_sumsq_mxfp4_powervsx_,
                                    nk_dots_recompute_mxfp4_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_powervsx_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp4_powervsx_, nk_dots_pack_mxfp4_powervsx_,
                                       nk_dots_tile_mxfp4_powervsx_, nk_dots_sumsq_mxfp4_powervsx_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_powervsx_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e2m3_powervsx_, nk_dots_pack_mxfp6e2m3_powervsx_,
                                    nk_dots_tile_mxfp6e2m3_powervsx_, nk_dots_sumsq_mxfp6e2m3_powervsx_,
                                    nk_dots_recompute_mxfp6e2m3_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_powervsx_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e2m3_powervsx_, nk_dots_pack_mxfp6e2m3_powervsx_,
                                       nk_dots_tile_mxfp6e2m3_powervsx_, nk_dots_sumsq_mxfp6e2m3_powervsx_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_powervsx_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e2m3_powervsx_, nk_dots_pack_mxfp6e2m3_powervsx_,
                                    nk_dots_tile_mxfp6e2m3_powervsx_, nk_dots_sumsq_mxfp6e2m3_powervsx_,
                                    nk_dots_recompute_mxfp6e2m3_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_powervsx_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e2m3_powervsx_, nk_dots_pack_mxfp6e2m3_powervsx_,
                                       nk_dots_tile_mxfp6e2m3_powervsx_, nk_dots_sumsq_mxfp6e2m3_powervsx_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_powervsx_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e3m2_powervsx_, nk_dots_pack_mxfp6e3m2_powervsx_,
                                    nk_dots_tile_mxfp6e3m2_powervsx_, nk_dots_sumsq_mxfp6e3m2_powervsx_,
                                    nk_dots_recompute_mxfp6e3m2_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_powervsx_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/1,
                                    /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e3m2_powervsx_, nk_dots_pack_mxfp6e3m2_powervsx_,
                                       nk_dots_tile_mxfp6e3m2_powervsx_, nk_dots_sumsq_mxfp6e3m2_powervsx_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_powervsx_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e3m2_powervsx_, nk_dots_pack_mxfp6e3m2_powervsx_,
                                    nk_dots_tile_mxfp6e3m2_powervsx_, nk_dots_sumsq_mxfp6e3m2_powervsx_,
                                    nk_dots_recompute_mxfp6e3m2_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_powervsx_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_i16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e3m2_powervsx_, nk_dots_pack_mxfp6e3m2_powervsx_,
                                       nk_dots_tile_mxfp6e3m2_powervsx_, nk_dots_sumsq_mxfp6e3m2_powervsx_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_powervsx_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t,
                                       nk_i16_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp8e4m3_powervsx_, nk_dots_pack_mxfp8e4m3_powervsx_,
                                    nk_dots_tile_mxfp8e4m3_powervsx_, nk_dots_sumsq_mxfp8e4m3_powervsx_,
                                    nk_dots_recompute_mxfp8e4m3_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_powervsx_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp8e4m3_powervsx_, nk_dots_pack_mxfp8e4m3_powervsx_,
                                       nk_dots_tile_mxfp8e4m3_powervsx_, nk_dots_sumsq_mxfp8e4m3_powervsx_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_powervsx_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp8e4m3_powervsx_, nk_dots_pack_mxfp8e4m3_powervsx_,
                                    nk_dots_tile_mxfp8e4m3_powervsx_, nk_dots_sumsq_mxfp8e4m3_powervsx_,
                                    nk_dots_recompute_mxfp8e4m3_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_powervsx_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp8e4m3_powervsx_, nk_dots_pack_mxfp8e4m3_powervsx_,
                                       nk_dots_tile_mxfp8e4m3_powervsx_, nk_dots_sumsq_mxfp8e4m3_powervsx_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_powervsx_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t,
                                       nk_f16_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp8e5m2_powervsx_, nk_dots_pack_mxfp8e5m2_powervsx_,
                                    nk_dots_tile_mxfp8e5m2_powervsx_, nk_dots_sumsq_mxfp8e5m2_powervsx_,
                                    nk_dots_recompute_mxfp8e5m2_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_powervsx_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp8e5m2_powervsx_, nk_dots_pack_mxfp8e5m2_powervsx_,
                                       nk_dots_tile_mxfp8e5m2_powervsx_, nk_dots_sumsq_mxfp8e5m2_powervsx_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_powervsx_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp8e5m2_powervsx_, nk_dots_pack_mxfp8e5m2_powervsx_,
                                    nk_dots_tile_mxfp8e5m2_powervsx_, nk_dots_sumsq_mxfp8e5m2_powervsx_,
                                    nk_dots_recompute_mxfp8e5m2_powervsx_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_powervsx_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_f16_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                    /*register_rows=*/1, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp8e5m2_powervsx_, nk_dots_pack_mxfp8e5m2_powervsx_,
                                       nk_dots_tile_mxfp8e5m2_powervsx_, nk_dots_sumsq_mxfp8e5m2_powervsx_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_powervsx_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t,
                                       nk_f16_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_POWERVSX // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 || \
    NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 ||  \
    NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3 ||             \
    NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("power9-vector"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("power9-vector")
#endif
#endif

#if NUMKONG_DTYPE_F32
nk_define_dots_normalized_entries_(angular, f32, powervsx, nk_f32_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f32_powervsx, nk_dots_symmetric_f32_powervsx,
                                   nk_angular_through_f64_from_dot_powervsx_, nk_dots_sumsq_f32_serial_,
                                   nk_load_b256_powervsx_, nk_partial_load_b64x4_powervsx_, nk_store_b256_powervsx_,
                                   nk_partial_store_b64x4_powervsx_)
nk_define_dots_normalized_entries_(euclidean, f32, powervsx, nk_f32_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f32_powervsx, nk_dots_symmetric_f32_powervsx,
                                   nk_euclidean_through_f64_from_dot_powervsx_, nk_dots_sumsq_f32_serial_,
                                   nk_load_b256_powervsx_, nk_partial_load_b64x4_powervsx_, nk_store_b256_powervsx_,
                                   nk_partial_store_b64x4_powervsx_)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_normalized_entries_(angular, bf16, powervsx, nk_bf16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_bf16_powervsx, nk_dots_symmetric_bf16_powervsx,
                                   nk_angular_through_f32_from_dot_powervsx_, nk_dots_sumsq_bf16_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_)
nk_define_dots_normalized_entries_(euclidean, bf16, powervsx, nk_bf16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_bf16_powervsx, nk_dots_symmetric_bf16_powervsx,
                                   nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_sumsq_bf16_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_normalized_entries_(angular, f16, powervsx, nk_f16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_f16_powervsx, nk_dots_symmetric_f16_powervsx,
                                   nk_angular_through_f32_from_dot_powervsx_, nk_dots_sumsq_f16_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_)
nk_define_dots_normalized_entries_(euclidean, f16, powervsx, nk_f16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_f16_powervsx, nk_dots_symmetric_f16_powervsx,
                                   nk_euclidean_through_f32_from_dot_powervsx_, nk_dots_sumsq_f16_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_)
#endif

#if NUMKONG_DTYPE_I8
nk_define_dots_normalized_entries_(angular, i8, powervsx, nk_i8_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i8_powervsx, nk_dots_symmetric_i8_powervsx,
                                   nk_angular_through_i32_from_dot_powervsx_, nk_dots_sumsq_i8_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_)
nk_define_dots_normalized_entries_(euclidean, i8, powervsx, nk_i8_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i8_powervsx, nk_dots_symmetric_i8_powervsx,
                                   nk_euclidean_through_u32_from_dot_powervsx_, nk_dots_sumsq_i8_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_normalized_entries_(angular, u8, powervsx, nk_u8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u8_powervsx, nk_dots_symmetric_u8_powervsx,
                                   nk_angular_through_u32_from_dot_powervsx_, nk_dots_sumsq_u8_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_)
nk_define_dots_normalized_entries_(euclidean, u8, powervsx, nk_u8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u8_powervsx, nk_dots_symmetric_u8_powervsx,
                                   nk_euclidean_through_u32_from_dot_powervsx_, nk_dots_sumsq_u8_serial_,
                                   nk_load_b128_powervsx_, nk_partial_load_b32x4_powervsx_, nk_store_b128_powervsx_,
                                   nk_partial_store_b32x4_powervsx_)
#endif

#if NUMKONG_DTYPE_F64
nk_define_dots_normalized_entries_(angular, f64, powervsx, nk_f64_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f64_powervsx, nk_dots_symmetric_f64_powervsx,
                                   nk_angular_through_f64_from_dot_powervsx_, nk_dots_sumsq_f64_serial_,
                                   nk_load_b256_powervsx_, nk_partial_load_b64x4_powervsx_, nk_store_b256_powervsx_,
                                   nk_partial_store_b64x4_powervsx_)
nk_define_dots_normalized_entries_(euclidean, f64, powervsx, nk_f64_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f64_powervsx, nk_dots_symmetric_f64_powervsx,
                                   nk_euclidean_through_f64_from_dot_powervsx_, nk_dots_sumsq_f64_serial_,
                                   nk_load_b256_powervsx_, nk_partial_load_b64x4_powervsx_, nk_store_b256_powervsx_,
                                   nk_partial_store_b64x4_powervsx_)
#endif

/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_(angulars, nvfp4, powervsx, nk_f32_t, nk_angulars_packed_nvfp4_powervsx_,
                        nk_angulars_symmetric_nvfp4_powervsx_)
nk_define_dots_entries_(euclideans, nvfp4, powervsx, nk_f32_t, nk_euclideans_packed_nvfp4_powervsx_,
                        nk_euclideans_symmetric_nvfp4_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_(angulars, mxfp4, powervsx, nk_f32_t, nk_angulars_packed_mxfp4_powervsx_,
                        nk_angulars_symmetric_mxfp4_powervsx_)
nk_define_dots_entries_(euclideans, mxfp4, powervsx, nk_f32_t, nk_euclideans_packed_mxfp4_powervsx_,
                        nk_euclideans_symmetric_mxfp4_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_(angulars, mxfp6e2m3, powervsx, nk_f32_t, nk_angulars_packed_mxfp6e2m3_powervsx_,
                        nk_angulars_symmetric_mxfp6e2m3_powervsx_)
nk_define_dots_entries_(euclideans, mxfp6e2m3, powervsx, nk_f32_t, nk_euclideans_packed_mxfp6e2m3_powervsx_,
                        nk_euclideans_symmetric_mxfp6e2m3_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_entries_(angulars, mxfp6e3m2, powervsx, nk_f32_t, nk_angulars_packed_mxfp6e3m2_powervsx_,
                        nk_angulars_symmetric_mxfp6e3m2_powervsx_)
nk_define_dots_entries_(euclideans, mxfp6e3m2, powervsx, nk_f32_t, nk_euclideans_packed_mxfp6e3m2_powervsx_,
                        nk_euclideans_symmetric_mxfp6e3m2_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_entries_(angulars, mxfp8e4m3, powervsx, nk_f32_t, nk_angulars_packed_mxfp8e4m3_powervsx_,
                        nk_angulars_symmetric_mxfp8e4m3_powervsx_)
nk_define_dots_entries_(euclideans, mxfp8e4m3, powervsx, nk_f32_t, nk_euclideans_packed_mxfp8e4m3_powervsx_,
                        nk_euclideans_symmetric_mxfp8e4m3_powervsx_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_entries_(angulars, mxfp8e5m2, powervsx, nk_f32_t, nk_angulars_packed_mxfp8e5m2_powervsx_,
                        nk_angulars_symmetric_mxfp8e5m2_powervsx_)
nk_define_dots_entries_(euclideans, mxfp8e5m2, powervsx, nk_f32_t, nk_euclideans_packed_mxfp8e5m2_powervsx_,
                        nk_euclideans_symmetric_mxfp8e5m2_powervsx_)
#endif

#if NUMKONG_DTYPE_F64 || NUMKONG_DTYPE_F32 || NUMKONG_DTYPE_F16 || NUMKONG_DTYPE_BF16 || NUMKONG_DTYPE_E4M3 || \
    NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 ||  \
    NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3 ||             \
    NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_POWERVSX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_PPC64_POWERVSX_
#endif // NUMKONG_ARCH_PPC64_
#endif // NUMKONG_SPATIALS_POWERVSX_H
