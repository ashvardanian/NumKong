/**
 *  @file include/numkong/spatials/serial.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for serial, non-SIMD, backends.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_SERIAL_H
#define NUMKONG_SPATIALS_SERIAL_H

#include "numkong/dots/serial.h" // `nk_dot_operand_scaled_f32x16_serial_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_SPATIALS

/*  Keep the serial instantiations below actually scalar, regardless of build type: they are the
 *  dispatch floor that runs on every CPU of the architecture. See dots/serial.h. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

/* Size bias for release. Gated on NDEBUG so Debug builds keep -O0 for stepping. */
#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("s", on)
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("Os")
#endif
#endif

#if NUMKONG_DTYPE_F64
nk_define_dots_normalized_entries_(angular, f64, serial, nk_f64_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f64_serial, nk_dots_symmetric_f64_serial,
                                   nk_angular_through_f64_from_dot_serial_, nk_dots_sumsq_f64_serial_,
                                   nk_load_b256_serial_, nk_partial_load_b64x4_serial_, nk_store_b256_serial_,
                                   nk_partial_store_b64x4_serial_)
nk_define_dots_normalized_entries_(euclidean, f64, serial, nk_f64_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f64_serial, nk_dots_symmetric_f64_serial,
                                   nk_euclidean_through_f64_from_dot_serial_, nk_dots_sumsq_f64_serial_,
                                   nk_load_b256_serial_, nk_partial_load_b64x4_serial_, nk_store_b256_serial_,
                                   nk_partial_store_b64x4_serial_)
#endif

#if NUMKONG_DTYPE_F32
nk_define_dots_normalized_entries_(angular, f32, serial, nk_f32_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f32_serial, nk_dots_symmetric_f32_serial,
                                   nk_angular_through_f64_from_dot_serial_, nk_dots_sumsq_f32_serial_,
                                   nk_load_b256_serial_, nk_partial_load_b64x4_serial_, nk_store_b256_serial_,
                                   nk_partial_store_b64x4_serial_)
nk_define_dots_normalized_entries_(euclidean, f32, serial, nk_f32_t, nk_f64_t, nk_f64_t, nk_f64_t, nk_b256_vec_t,
                                   nk_dots_packed_f32_serial, nk_dots_symmetric_f32_serial,
                                   nk_euclidean_through_f64_from_dot_serial_, nk_dots_sumsq_f32_serial_,
                                   nk_load_b256_serial_, nk_partial_load_b64x4_serial_, nk_store_b256_serial_,
                                   nk_partial_store_b64x4_serial_)
#endif

#if NUMKONG_DTYPE_F16
nk_define_dots_normalized_entries_(angular, f16, serial, nk_f16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_f16_serial, nk_dots_symmetric_f16_serial,
                                   nk_angular_through_f32_from_dot_serial_, nk_dots_sumsq_f16_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, f16, serial, nk_f16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_f16_serial, nk_dots_symmetric_f16_serial,
                                   nk_euclidean_through_f32_from_dot_serial_, nk_dots_sumsq_f16_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dots_normalized_entries_(angular, bf16, serial, nk_bf16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_bf16_serial, nk_dots_symmetric_bf16_serial,
                                   nk_angular_through_f32_from_dot_serial_, nk_dots_sumsq_bf16_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, bf16, serial, nk_bf16_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_bf16_serial, nk_dots_symmetric_bf16_serial,
                                   nk_euclidean_through_f32_from_dot_serial_, nk_dots_sumsq_bf16_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_normalized_entries_(angular, e4m3, serial, nk_e4m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_serial, nk_dots_symmetric_e4m3_serial,
                                   nk_angular_through_f32_from_dot_serial_, nk_dots_sumsq_e4m3_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, e4m3, serial, nk_e4m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_serial, nk_dots_symmetric_e4m3_serial,
                                   nk_euclidean_through_f32_from_dot_serial_, nk_dots_sumsq_e4m3_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_normalized_entries_(angular, e5m2, serial, nk_e5m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_serial, nk_dots_symmetric_e5m2_serial,
                                   nk_angular_through_f32_from_dot_serial_, nk_dots_sumsq_e5m2_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, e5m2, serial, nk_e5m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_serial, nk_dots_symmetric_e5m2_serial,
                                   nk_euclidean_through_f32_from_dot_serial_, nk_dots_sumsq_e5m2_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_normalized_entries_(angular, e2m3, serial, nk_e2m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_serial, nk_dots_symmetric_e2m3_serial,
                                   nk_angular_through_f32_from_dot_serial_, nk_dots_sumsq_e2m3_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, e2m3, serial, nk_e2m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m3_serial, nk_dots_symmetric_e2m3_serial,
                                   nk_euclidean_through_f32_from_dot_serial_, nk_dots_sumsq_e2m3_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_normalized_entries_(angular, e2m1, serial, nk_e2m1x2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m1_serial, nk_dots_symmetric_e2m1_serial,
                                   nk_angular_through_f32_from_dot_serial_, nk_dots_sumsq_e2m1_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, e2m1, serial, nk_e2m1x2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e2m1_serial, nk_dots_symmetric_e2m1_serial,
                                   nk_euclidean_through_f32_from_dot_serial_, nk_dots_sumsq_e2m1_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_nvfp4_serial_, nk_dots_pack_nvfp4_serial_,
                                    nk_dots_tile_nvfp4_serial_, nk_dots_sumsq_nvfp4_serial_,
                                    nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_serial_, nk_angular_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_e2m1x2_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_nvfp4_serial_, nk_dots_pack_nvfp4_serial_,
                                       nk_dots_tile_nvfp4_serial_, nk_dots_sumsq_nvfp4_serial_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_serial_,
                                       nk_angular_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_e2m1x2_t,
                                       /*normalized=*/1, /*prepare_norms=*/1,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/4)
nk_define_dots_packed_block_scaled_(nk_euclideans_packed_nvfp4_serial_, nk_dots_pack_nvfp4_serial_,
                                    nk_dots_tile_nvfp4_serial_, nk_dots_sumsq_nvfp4_serial_,
                                    nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_serial_, nk_euclidean_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_e2m1x2_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_nvfp4_serial_, nk_dots_pack_nvfp4_serial_,
                                       nk_dots_tile_nvfp4_serial_, nk_dots_sumsq_nvfp4_serial_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_serial_,
                                       nk_euclidean_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_e2m1x2_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/4)

nk_define_dots_entries_(angulars, nvfp4, serial, nk_f32_t, nk_angulars_packed_nvfp4_serial_,
                        nk_angulars_symmetric_nvfp4_serial_)
nk_define_dots_entries_(euclideans, nvfp4, serial, nk_f32_t, nk_euclideans_packed_nvfp4_serial_,
                        nk_euclideans_symmetric_nvfp4_serial_)
#endif
#if NUMKONG_DTYPE_MXFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp4_serial_, nk_dots_pack_mxfp4_serial_,
                                    nk_dots_tile_mxfp4_serial_, nk_dots_sumsq_mxfp4_serial_,
                                    nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_serial_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_e2m1x2_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp4_serial_, nk_dots_pack_mxfp4_serial_,
                                       nk_dots_tile_mxfp4_serial_, nk_dots_sumsq_mxfp4_serial_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_serial_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_e2m1x2_t,
                                       /*normalized=*/1, /*prepare_norms=*/1,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/4)
nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp4_serial_, nk_dots_pack_mxfp4_serial_,
                                    nk_dots_tile_mxfp4_serial_, nk_dots_sumsq_mxfp4_serial_,
                                    nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_serial_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_e2m1x2_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp4_serial_, nk_dots_pack_mxfp4_serial_,
                                       nk_dots_tile_mxfp4_serial_, nk_dots_sumsq_mxfp4_serial_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_serial_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_e2m1x2_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/4)

nk_define_dots_entries_(angulars, mxfp4, serial, nk_f32_t, nk_angulars_packed_mxfp4_serial_,
                        nk_angulars_symmetric_mxfp4_serial_)
nk_define_dots_entries_(euclideans, mxfp4, serial, nk_f32_t, nk_euclideans_packed_mxfp4_serial_,
                        nk_euclideans_symmetric_mxfp4_serial_)
#endif
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp8e4m3_serial_, nk_dots_pack_mxfp8e4m3_serial_,
                                    nk_dots_tile_mxfp8e4m3_serial_, nk_dots_sumsq_mxfp8e4m3_serial_,
                                    nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_serial_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_e4m3_t, /*normalized=*/1,
                                    /*prepare_norms=*/1, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp8e4m3_serial_, nk_dots_pack_mxfp8e4m3_serial_,
                                       nk_dots_tile_mxfp8e4m3_serial_, nk_dots_sumsq_mxfp8e4m3_serial_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_serial_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_e4m3_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp8e4m3_serial_, nk_dots_pack_mxfp8e4m3_serial_,
                                    nk_dots_tile_mxfp8e4m3_serial_, nk_dots_sumsq_mxfp8e4m3_serial_,
                                    nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_serial_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_e4m3_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp8e4m3_serial_, nk_dots_pack_mxfp8e4m3_serial_,
                                       nk_dots_tile_mxfp8e4m3_serial_, nk_dots_sumsq_mxfp8e4m3_serial_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_serial_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t,
                                       nk_e4m3_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/4)

nk_define_dots_entries_(angulars, mxfp8e4m3, serial, nk_f32_t, nk_angulars_packed_mxfp8e4m3_serial_,
                        nk_angulars_symmetric_mxfp8e4m3_serial_)
nk_define_dots_entries_(euclideans, mxfp8e4m3, serial, nk_f32_t, nk_euclideans_packed_mxfp8e4m3_serial_,
                        nk_euclideans_symmetric_mxfp8e4m3_serial_)
#endif
#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e2m3_serial_, nk_dots_pack_mxfp6e2m3_serial_,
                                    nk_dots_tile_mxfp6e2m3_serial_, nk_dots_sumsq_mxfp6e2m3_serial_,
                                    nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_serial_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_e2m3_t, /*normalized=*/1,
                                    /*prepare_norms=*/1, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e2m3_serial_, nk_dots_pack_mxfp6e2m3_serial_,
                                       nk_dots_tile_mxfp6e2m3_serial_, nk_dots_sumsq_mxfp6e2m3_serial_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_serial_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_e2m3_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e2m3_serial_, nk_dots_pack_mxfp6e2m3_serial_,
                                    nk_dots_tile_mxfp6e2m3_serial_, nk_dots_sumsq_mxfp6e2m3_serial_,
                                    nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_serial_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_e2m3_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e2m3_serial_, nk_dots_pack_mxfp6e2m3_serial_,
                                       nk_dots_tile_mxfp6e2m3_serial_, nk_dots_sumsq_mxfp6e2m3_serial_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_serial_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t,
                                       nk_e2m3_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/4)

nk_define_dots_entries_(angulars, mxfp6e2m3, serial, nk_f32_t, nk_angulars_packed_mxfp6e2m3_serial_,
                        nk_angulars_symmetric_mxfp6e2m3_serial_)
nk_define_dots_entries_(euclideans, mxfp6e2m3, serial, nk_f32_t, nk_euclideans_packed_mxfp6e2m3_serial_,
                        nk_euclideans_symmetric_mxfp6e2m3_serial_)
#endif
#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e3m2_serial_, nk_dots_pack_mxfp6e3m2_serial_,
                                    nk_dots_tile_mxfp6e3m2_serial_, nk_dots_sumsq_mxfp6e3m2_serial_,
                                    nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_serial_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_e3m2_t, /*normalized=*/1,
                                    /*prepare_norms=*/1, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e3m2_serial_, nk_dots_pack_mxfp6e3m2_serial_,
                                       nk_dots_tile_mxfp6e3m2_serial_, nk_dots_sumsq_mxfp6e3m2_serial_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_serial_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_e3m2_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e3m2_serial_, nk_dots_pack_mxfp6e3m2_serial_,
                                    nk_dots_tile_mxfp6e3m2_serial_, nk_dots_sumsq_mxfp6e3m2_serial_,
                                    nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_serial_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_e3m2_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e3m2_serial_, nk_dots_pack_mxfp6e3m2_serial_,
                                       nk_dots_tile_mxfp6e3m2_serial_, nk_dots_sumsq_mxfp6e3m2_serial_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_serial_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t,
                                       nk_e3m2_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/4)

nk_define_dots_entries_(angulars, mxfp6e3m2, serial, nk_f32_t, nk_angulars_packed_mxfp6e3m2_serial_,
                        nk_angulars_symmetric_mxfp6e3m2_serial_)
nk_define_dots_entries_(euclideans, mxfp6e3m2, serial, nk_f32_t, nk_euclideans_packed_mxfp6e3m2_serial_,
                        nk_euclideans_symmetric_mxfp6e3m2_serial_)
#endif
#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp8e5m2_serial_, nk_dots_pack_mxfp8e5m2_serial_,
                                    nk_dots_tile_mxfp8e5m2_serial_, nk_dots_sumsq_mxfp8e5m2_serial_,
                                    nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_serial_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_e5m2_t, /*normalized=*/1,
                                    /*prepare_norms=*/1, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp8e5m2_serial_, nk_dots_pack_mxfp8e5m2_serial_,
                                       nk_dots_tile_mxfp8e5m2_serial_, nk_dots_sumsq_mxfp8e5m2_serial_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_serial_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_e5m2_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp8e5m2_serial_, nk_dots_pack_mxfp8e5m2_serial_,
                                    nk_dots_tile_mxfp8e5m2_serial_, nk_dots_sumsq_mxfp8e5m2_serial_,
                                    nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_serial_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_e5m2_t, /*normalized=*/1,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                    /*register_rows=*/4, /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp8e5m2_serial_, nk_dots_pack_mxfp8e5m2_serial_,
                                       nk_dots_tile_mxfp8e5m2_serial_, nk_dots_sumsq_mxfp8e5m2_serial_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_serial_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t,
                                       nk_e5m2_t, /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1,
                                       /*register_rows=*/4, /*register_columns=*/4)

nk_define_dots_entries_(angulars, mxfp8e5m2, serial, nk_f32_t, nk_angulars_packed_mxfp8e5m2_serial_,
                        nk_angulars_symmetric_mxfp8e5m2_serial_)
nk_define_dots_entries_(euclideans, mxfp8e5m2, serial, nk_f32_t, nk_euclideans_packed_mxfp8e5m2_serial_,
                        nk_euclideans_symmetric_mxfp8e5m2_serial_)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_normalized_entries_(angular, e3m2, serial, nk_e3m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e3m2_serial, nk_dots_symmetric_e3m2_serial,
                                   nk_angular_through_f32_from_dot_serial_, nk_dots_sumsq_e3m2_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, e3m2, serial, nk_e3m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e3m2_serial, nk_dots_symmetric_e3m2_serial,
                                   nk_euclidean_through_f32_from_dot_serial_, nk_dots_sumsq_e3m2_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_I8
nk_define_dots_normalized_entries_(angular, i8, serial, nk_i8_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i8_serial, nk_dots_symmetric_i8_serial,
                                   nk_angular_through_i32_from_dot_serial_, nk_dots_sumsq_i8_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, i8, serial, nk_i8_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i8_serial, nk_dots_symmetric_i8_serial,
                                   nk_euclidean_through_u32_from_dot_serial_, nk_dots_sumsq_i8_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_normalized_entries_(angular, u8, serial, nk_u8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u8_serial, nk_dots_symmetric_u8_serial,
                                   nk_angular_through_u32_from_dot_serial_, nk_dots_sumsq_u8_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, u8, serial, nk_u8_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u8_serial, nk_dots_symmetric_u8_serial,
                                   nk_euclidean_through_u32_from_dot_serial_, nk_dots_sumsq_u8_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_I4
nk_define_dots_normalized_entries_(angular, i4, serial, nk_i4x2_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i4_serial, nk_dots_symmetric_i4_serial,
                                   nk_angular_through_i32_from_dot_serial_, nk_dots_sumsq_i4_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, i4, serial, nk_i4x2_t, nk_i32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_i4_serial, nk_dots_symmetric_i4_serial,
                                   nk_euclidean_through_u32_from_dot_serial_, nk_dots_sumsq_i4_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if NUMKONG_DTYPE_U4
nk_define_dots_normalized_entries_(angular, u4, serial, nk_u4x2_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u4_serial, nk_dots_symmetric_u4_serial,
                                   nk_angular_through_u32_from_dot_serial_, nk_dots_sumsq_u4_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
nk_define_dots_normalized_entries_(euclidean, u4, serial, nk_u4x2_t, nk_u32_t, nk_u32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_u4_serial, nk_dots_symmetric_u4_serial,
                                   nk_euclidean_through_u32_from_dot_serial_, nk_dots_sumsq_u4_serial_,
                                   nk_load_b128_serial_, nk_partial_load_b32x4_serial_, nk_store_b128_serial_,
                                   nk_partial_store_b32x4_serial_)
#endif

#if defined(NDEBUG)
#if defined(_MSC_VER)
#pragma optimize("", on)
#elif defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_SPATIALS

#endif // NUMKONG_TARGET_SERIAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_SPATIALS_SERIAL_H
