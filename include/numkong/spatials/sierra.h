/**
 *  @file include/numkong/spatials/sierra.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for Sierra Forest, AVX-VNNI-INT8.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_SIERRA_H
#define NUMKONG_SPATIALS_SIERRA_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SIERRA_

#include "numkong/spatial/haswell.h" // `nk_angular_through_f32_from_dot_haswell_`
#include "numkong/spatial/serial.h"  // `nk_angular_from_wide_f32_serial_`
#include "numkong/dots/sierra.h"     // `nk_dots_sumsq_i8_sierra_`
#include "numkong/dots/serial.h"     // `nk_dots_scales_to_f32_serial_`, `nk_define_dots_normalized_entries_`
#include "numkong/reduce/haswell.h"  // `nk_reduce_add_i32x8_haswell_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,avxvnni,avxvnniint8"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "avxvnni", "avxvnniint8")
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_nvfp4_sierra_, nk_dots_pack_nvfp4_sierra_,
                                    nk_dots_tile_nvfp4_sierra_, nk_dots_sumsq_nvfp4_sierra_,
                                    nk_dots_recompute_nvfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_nvfp4_sierra_, nk_dots_pack_nvfp4_sierra_,
                                       nk_dots_tile_nvfp4_sierra_, nk_dots_sumsq_nvfp4_sierra_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_haswell_,
                                       nk_angular_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/1,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_nvfp4_sierra_, nk_dots_pack_nvfp4_sierra_,
                                    nk_dots_tile_nvfp4_sierra_, nk_dots_sumsq_nvfp4_sierra_,
                                    nk_dots_recompute_nvfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_nvfp4_sierra_, nk_dots_pack_nvfp4_sierra_,
                                       nk_dots_tile_nvfp4_sierra_, nk_dots_sumsq_nvfp4_sierra_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_haswell_,
                                       nk_euclidean_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp4_sierra_, nk_dots_pack_mxfp4_sierra_,
                                    nk_dots_tile_mxfp4_sierra_, nk_dots_sumsq_mxfp4_sierra_,
                                    nk_dots_recompute_mxfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp4_sierra_, nk_dots_pack_mxfp4_sierra_,
                                       nk_dots_tile_mxfp4_sierra_, nk_dots_sumsq_mxfp4_sierra_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_haswell_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/1,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp4_sierra_, nk_dots_pack_mxfp4_sierra_,
                                    nk_dots_tile_mxfp4_sierra_, nk_dots_sumsq_mxfp4_sierra_,
                                    nk_dots_recompute_mxfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp4_sierra_, nk_dots_pack_mxfp4_sierra_,
                                       nk_dots_tile_mxfp4_sierra_, nk_dots_sumsq_mxfp4_sierra_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_haswell_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/1,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e2m3_sierra_, nk_dots_pack_mxfp6e2m3_sierra_,
                                    nk_dots_tile_mxfp6e2m3_sierra_, nk_dots_sumsq_mxfp6e2m3_sierra_,
                                    nk_dots_recompute_mxfp6e2m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e2m3_sierra_, nk_dots_pack_mxfp6e2m3_sierra_,
                                       nk_dots_tile_mxfp6e2m3_sierra_, nk_dots_sumsq_mxfp6e2m3_sierra_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_haswell_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                       /*register_rows=*/1, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e2m3_sierra_, nk_dots_pack_mxfp6e2m3_sierra_,
                                    nk_dots_tile_mxfp6e2m3_sierra_, nk_dots_sumsq_mxfp6e2m3_sierra_,
                                    nk_dots_recompute_mxfp6e2m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_haswell_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/1,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e2m3_sierra_, nk_dots_pack_mxfp6e2m3_sierra_,
                                       nk_dots_tile_mxfp6e2m3_sierra_, nk_dots_sumsq_mxfp6e2m3_sierra_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_haswell_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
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

#if NUMKONG_TARGET_SIERRA // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_NVFP4 || \
    NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,avxvnni,avxvnniint8"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "avxvnni", "avxvnniint8")
#endif
#endif

#if NUMKONG_DTYPE_I8
nk_define_dots_normalized_entries_(angular, i8, sierra, nk_i8_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i8_sierra, nk_dots_symmetric_i8_sierra,
                                   nk_angular_through_i32_from_dot_haswell_, nk_dots_sumsq_i8_sierra_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_)

nk_define_dots_normalized_entries_(euclidean, i8, sierra, nk_i8_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i8_sierra, nk_dots_symmetric_i8_sierra,
                                   nk_euclidean_through_u32_from_dot_haswell_, nk_dots_sumsq_i8_sierra_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_normalized_entries_(angular, u8, sierra, nk_u8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u8_sierra, nk_dots_symmetric_u8_sierra,
                                   nk_angular_through_u32_from_dot_haswell_, nk_dots_sumsq_u8_sierra_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_)

nk_define_dots_normalized_entries_(euclidean, u8, sierra, nk_u8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u8_sierra, nk_dots_symmetric_u8_sierra,
                                   nk_euclidean_through_u32_from_dot_haswell_, nk_dots_sumsq_u8_sierra_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_normalized_entries_(angular, e2m3, sierra, nk_e2m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_sierra, nk_dots_symmetric_e2m3_sierra,
                                   nk_angular_through_f32_from_dot_haswell_, nk_dots_sumsq_e2m3_sierra_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_)
nk_define_dots_normalized_entries_(euclidean, e2m3, sierra, nk_e2m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_sierra, nk_dots_symmetric_e2m3_sierra,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_sumsq_e2m3_sierra_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_normalized_entries_(angular, e2m1, sierra, nk_e2m1x2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m1_sierra, nk_dots_symmetric_e2m1_sierra,
                                   nk_angular_through_f32_from_dot_haswell_, nk_dots_sumsq_e2m1_serial_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_)
nk_define_dots_normalized_entries_(euclidean, e2m1, sierra, nk_e2m1x2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m1_sierra, nk_dots_symmetric_e2m1_sierra,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_sumsq_e2m1_serial_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_haswell_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_haswell_)
#endif

/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_(angulars, nvfp4, sierra, nk_f32_t, nk_angulars_packed_nvfp4_sierra_,
                        nk_angulars_symmetric_nvfp4_sierra_)
nk_define_dots_entries_(euclideans, nvfp4, sierra, nk_f32_t, nk_euclideans_packed_nvfp4_sierra_,
                        nk_euclideans_symmetric_nvfp4_sierra_)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_(angulars, mxfp4, sierra, nk_f32_t, nk_angulars_packed_mxfp4_sierra_,
                        nk_angulars_symmetric_mxfp4_sierra_)
nk_define_dots_entries_(euclideans, mxfp4, sierra, nk_f32_t, nk_euclideans_packed_mxfp4_sierra_,
                        nk_euclideans_symmetric_mxfp4_sierra_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_(angulars, mxfp6e2m3, sierra, nk_f32_t, nk_angulars_packed_mxfp6e2m3_sierra_,
                        nk_angulars_symmetric_mxfp6e2m3_sierra_)
nk_define_dots_entries_(euclideans, mxfp6e2m3, sierra, nk_f32_t, nk_euclideans_packed_mxfp6e2m3_sierra_,
                        nk_euclideans_symmetric_mxfp6e2m3_sierra_)
#endif

#if NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_I8 || NUMKONG_DTYPE_U8 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_NVFP4 || \
    NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_SIERRA

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SIERRA_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIALS_SIERRA_H
