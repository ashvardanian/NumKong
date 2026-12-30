/**
 *  @file include/numkong/spatials/neonsdot.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for NEON signed/unsigned dot product.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_NEONSDOT_H
#define NUMKONG_SPATIALS_NEONSDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONSDOT_

#include "numkong/spatial/neon.h"  // `nk_angular_through_f32_from_dot_neon_`
#include "numkong/dots/neonsdot.h" // `nk_dots_sumsq_i8_neonsdot_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_nvfp4_neonsdot_, nk_dots_pack_nvfp4_neonsdot_,
                                    nk_dots_tile_nvfp4_neonsdot_, nk_dots_sumsq_nvfp4_neonsdot_,
                                    nk_dots_recompute_nvfp4_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_nvfp4_neonsdot_, nk_dots_pack_nvfp4_neonsdot_,
                                       nk_dots_tile_nvfp4_neonsdot_, nk_dots_sumsq_nvfp4_neonsdot_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_nvfp4_neonsdot_, nk_dots_pack_nvfp4_neonsdot_,
                                    nk_dots_tile_nvfp4_neonsdot_, nk_dots_sumsq_nvfp4_neonsdot_,
                                    nk_dots_recompute_nvfp4_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_nvfp4_neonsdot_, nk_dots_pack_nvfp4_neonsdot_,
                                       nk_dots_tile_nvfp4_neonsdot_, nk_dots_sumsq_nvfp4_neonsdot_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp4_neonsdot_, nk_dots_pack_mxfp4_neonsdot_,
                                    nk_dots_tile_mxfp4_neonsdot_, nk_dots_sumsq_mxfp4_neonsdot_,
                                    nk_dots_recompute_mxfp4_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp4_neonsdot_, nk_dots_pack_mxfp4_neonsdot_,
                                       nk_dots_tile_mxfp4_neonsdot_, nk_dots_sumsq_mxfp4_neonsdot_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/8)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp4_neonsdot_, nk_dots_pack_mxfp4_neonsdot_,
                                    nk_dots_tile_mxfp4_neonsdot_, nk_dots_sumsq_mxfp4_neonsdot_,
                                    nk_dots_recompute_mxfp4_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp4_neonsdot_, nk_dots_pack_mxfp4_neonsdot_,
                                       nk_dots_tile_mxfp4_neonsdot_, nk_dots_sumsq_mxfp4_neonsdot_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e2m3_neonsdot_, nk_dots_pack_mxfp6e2m3_neonsdot_,
                                    nk_dots_tile_mxfp6e2m3_neonsdot_, nk_dots_sumsq_mxfp6e2m3_neonsdot_,
                                    nk_dots_recompute_mxfp6e2m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_angular_f32x4_from_relative_neon_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e2m3_neonsdot_, nk_dots_pack_mxfp6e2m3_neonsdot_,
                                       nk_dots_tile_mxfp6e2m3_neonsdot_, nk_dots_sumsq_mxfp6e2m3_neonsdot_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_angular_f32x4_from_relative_neon_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/8)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e2m3_neonsdot_, nk_dots_pack_mxfp6e2m3_neonsdot_,
                                    nk_dots_tile_mxfp6e2m3_neonsdot_, nk_dots_sumsq_mxfp6e2m3_neonsdot_,
                                    nk_dots_recompute_mxfp6e2m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_euclidean_f32x4_from_relative_neon_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e2m3_neonsdot_, nk_dots_pack_mxfp6e2m3_neonsdot_,
                                       nk_dots_tile_mxfp6e2m3_neonsdot_, nk_dots_sumsq_mxfp6e2m3_neonsdot_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_euclidean_f32x4_from_relative_neon_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/8)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_NEONSDOT // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_I4 || NUMKONG_DTYPE_U4 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif
#endif

#if NUMKONG_DTYPE_I8
nk_define_dots_normalized_entries_(angular, i8, neonsdot, nk_i8_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i8_neonsdot, nk_dots_symmetric_i8_neonsdot,
                                   nk_angular_through_i32_from_dot_neon_, nk_dots_sumsq_i8_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, i8, neonsdot, nk_i8_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i8_neonsdot, nk_dots_symmetric_i8_neonsdot,
                                   nk_euclidean_through_i32_from_dot_neon_, nk_dots_sumsq_i8_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_normalized_entries_(angular, u8, neonsdot, nk_u8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u8_neonsdot, nk_dots_symmetric_u8_neonsdot,
                                   nk_angular_through_u32_from_dot_neon_, nk_dots_sumsq_u8_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, u8, neonsdot, nk_u8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u8_neonsdot, nk_dots_symmetric_u8_neonsdot,
                                   nk_euclidean_through_u32_from_dot_neon_, nk_dots_sumsq_u8_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_I4
nk_define_dots_normalized_entries_(angular, i4, neonsdot, nk_i4x2_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i4_neonsdot, nk_dots_symmetric_i4_neonsdot,
                                   nk_angular_through_i32_from_dot_neon_, nk_dots_sumsq_i4_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, i4, neonsdot, nk_i4x2_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i4_neonsdot, nk_dots_symmetric_i4_neonsdot,
                                   nk_euclidean_through_i32_from_dot_neon_, nk_dots_sumsq_i4_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_U4
nk_define_dots_normalized_entries_(angular, u4, neonsdot, nk_u4x2_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u4_neonsdot, nk_dots_symmetric_u4_neonsdot,
                                   nk_angular_through_u32_from_dot_neon_, nk_dots_sumsq_u4_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, u4, neonsdot, nk_u4x2_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u4_neonsdot, nk_dots_symmetric_u4_neonsdot,
                                   nk_euclidean_through_u32_from_dot_neon_, nk_dots_sumsq_u4_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_normalized_entries_(angular, e2m3, neonsdot, nk_e2m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_neonsdot, nk_dots_symmetric_e2m3_neonsdot,
                                   nk_angular_through_f32_from_dot_neon_, nk_dots_sumsq_e2m3_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, e2m3, neonsdot, nk_e2m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_neonsdot, nk_dots_symmetric_e2m3_neonsdot,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_sumsq_e2m3_neonsdot_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_normalized_entries_(angular, e2m1, neonsdot, nk_e2m1x2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m1_neonsdot, nk_dots_symmetric_e2m1_neonsdot,
                                   nk_angular_through_f32_from_dot_neon_, nk_dots_sumsq_e2m1_serial_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, e2m1, neonsdot, nk_e2m1x2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m1_neonsdot, nk_dots_symmetric_e2m1_neonsdot,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_sumsq_e2m1_serial_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_normalized_entries_(angular, e3m2, neonsdot, nk_e3m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e3m2_neonsdot, nk_dots_symmetric_e3m2_neonsdot,
                                   nk_angular_through_f32_from_dot_neon_, nk_dots_sumsq_e3m2_neon_, nk_load_b128_neon_,
                                   nk_partial_load_b32x4_neon_, nk_store_b128_neon_, nk_partial_store_b32x4_neon_)
nk_define_dots_normalized_entries_(euclidean, e3m2, neonsdot, nk_e3m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e3m2_neonsdot, nk_dots_symmetric_e3m2_neonsdot,
                                   nk_euclidean_through_f32_from_dot_neon_, nk_dots_sumsq_e3m2_neon_,
                                   nk_load_b128_neon_, nk_partial_load_b32x4_neon_, nk_store_b128_neon_,
                                   nk_partial_store_b32x4_neon_)
#endif

#if NUMKONG_DTYPE_NVFP4
/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
nk_define_dots_entries_(angulars, nvfp4, neonsdot, nk_f32_t, nk_angulars_packed_nvfp4_neonsdot_,
                        nk_angulars_symmetric_nvfp4_neonsdot_)
nk_define_dots_entries_(euclideans, nvfp4, neonsdot, nk_f32_t, nk_euclideans_packed_nvfp4_neonsdot_,
                        nk_euclideans_symmetric_nvfp4_neonsdot_)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_(angulars, mxfp4, neonsdot, nk_f32_t, nk_angulars_packed_mxfp4_neonsdot_,
                        nk_angulars_symmetric_mxfp4_neonsdot_)
nk_define_dots_entries_(euclideans, mxfp4, neonsdot, nk_f32_t, nk_euclideans_packed_mxfp4_neonsdot_,
                        nk_euclideans_symmetric_mxfp4_neonsdot_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_(angulars, mxfp6e2m3, neonsdot, nk_f32_t, nk_angulars_packed_mxfp6e2m3_neonsdot_,
                        nk_angulars_symmetric_mxfp6e2m3_neonsdot_)
nk_define_dots_entries_(euclideans, mxfp6e2m3, neonsdot, nk_f32_t, nk_euclideans_packed_mxfp6e2m3_neonsdot_,
                        nk_euclideans_symmetric_mxfp6e2m3_neonsdot_)
#endif

#if NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_I4 || NUMKONG_DTYPE_U4 || NUMKONG_DTYPE_E2M3 || \
    NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_NEONSDOT

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONSDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_SPATIALS_NEONSDOT_H
