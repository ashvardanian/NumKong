/**
 *  @file include/numkong/spatials/diamond.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated batched spatial distances for Diamond Rapids.
 *
 *  @sa c/numkong/spatials.h
 *
 *  Uses VCVTHF82PH/VCVTBF82PH + VDPPHPS via the batched dots/ infrastructure, then derives angular
 *  and Euclidean distances.
 */
#ifndef NUMKONG_SPATIALS_DIAMOND_H
#define NUMKONG_SPATIALS_DIAMOND_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_DIAMOND_

#include "numkong/spatial/haswell.h" // `nk_angular_through_f32_from_dot_haswell_`
#include "numkong/dots/diamond.h"    // `nk_dot_update_scaled_nvfp4x128_diamond_`
#include "numkong/dots/serial.h"     // `nk_dots_scales_to_f32_serial_`, `nk_define_dots_packed_block_scaled_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__) && __clang_major__ >= 22
#pragma clang attribute push(                                                                                \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                                    \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2-512,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "avx10.2", "f16c", "fma", \
                   "bmi", "bmi2")
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_nvfp4_diamond_, nk_dots_pack_nvfp4_diamond_,
                                    nk_dots_tile_nvfp4_diamond_, nk_dots_sumsq_nvfp4_diamond_,
                                    nk_dots_recompute_nvfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_nvfp4_diamond_, nk_dots_pack_nvfp4_diamond_,
                                       nk_dots_tile_nvfp4_diamond_, nk_dots_sumsq_nvfp4_diamond_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_haswell_,
                                       nk_angular_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/1,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_nvfp4_diamond_, nk_dots_pack_nvfp4_diamond_,
                                    nk_dots_tile_nvfp4_diamond_, nk_dots_sumsq_nvfp4_diamond_,
                                    nk_dots_recompute_nvfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_skylake_, nk_euclidean_from_wide_f32_serial_,
                                    nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_nvfp4_diamond_, nk_dots_pack_nvfp4_diamond_,
                                       nk_dots_tile_nvfp4_diamond_, nk_dots_sumsq_nvfp4_diamond_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_skylake_,
                                       nk_euclidean_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp4_diamond_, nk_dots_pack_mxfp4_diamond_,
                                    nk_dots_tile_mxfp4_diamond_, nk_dots_sumsq_mxfp4_diamond_,
                                    nk_dots_recompute_mxfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp4_diamond_, nk_dots_pack_mxfp4_diamond_,
                                       nk_dots_tile_mxfp4_diamond_, nk_dots_sumsq_mxfp4_diamond_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_haswell_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/1,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp4_diamond_, nk_dots_pack_mxfp4_diamond_,
                                    nk_dots_tile_mxfp4_diamond_, nk_dots_sumsq_mxfp4_diamond_,
                                    nk_dots_recompute_mxfp4_haswell_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_skylake_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp4_diamond_, nk_dots_pack_mxfp4_diamond_,
                                       nk_dots_tile_mxfp4_diamond_, nk_dots_sumsq_mxfp4_diamond_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_skylake_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/1, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_packed_block_scaled_(nk_angulars_packed_mxfp6e2m3_diamond_, nk_dots_pack_mxfp6e2m3_diamond_,
                                    nk_dots_tile_mxfp6e2m3_diamond_, nk_dots_sumsq_mxfp6e2m3_diamond_,
                                    nk_dots_recompute_mxfp6e2m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_angular_f32x4_from_prepared_haswell_, nk_angular_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/1,
                                    /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_angulars_symmetric_mxfp6e2m3_diamond_, nk_dots_pack_mxfp6e2m3_diamond_,
                                       nk_dots_tile_mxfp6e2m3_diamond_, nk_dots_sumsq_mxfp6e2m3_diamond_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_angular_f32x4_from_prepared_haswell_,
                                       nk_angular_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/1, /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1,
                                       /*register_rows=*/2, /*register_columns=*/4)

nk_define_dots_packed_block_scaled_(nk_euclideans_packed_mxfp6e2m3_diamond_, nk_dots_pack_mxfp6e2m3_diamond_,
                                    nk_dots_tile_mxfp6e2m3_diamond_, nk_dots_sumsq_mxfp6e2m3_diamond_,
                                    nk_dots_recompute_mxfp6e2m3_haswell_, nk_dots_scales_stage_serial_,
                                    nk_euclidean_f32x4_from_relative_skylake_, nk_euclidean_from_wide_f32_serial_,
                                    nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/1, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_euclideans_symmetric_mxfp6e2m3_diamond_, nk_dots_pack_mxfp6e2m3_diamond_,
                                       nk_dots_tile_mxfp6e2m3_diamond_, nk_dots_sumsq_mxfp6e2m3_diamond_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_serial_,
                                       nk_dots_scales_table_serial_, nk_euclidean_f32x4_from_relative_skylake_,
                                       nk_euclidean_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/1,
                                       /*prepare_norms=*/0, /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/1,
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

#if NUMKONG_TARGET_DIAMOND // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_NVFP4 || NUMKONG_DTYPE_MXFP4 || NUMKONG_DTYPE_MXFP6E2M3
#if defined(__clang__) && __clang_major__ >= 22
#pragma clang attribute push(                                                                                \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__clang__)
#pragma clang attribute push(                                                                                    \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx10.2-512,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "avx10.2", "f16c", "fma", \
                   "bmi", "bmi2")
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_normalized_entries_(angular, e4m3, diamond, nk_e4m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_diamond, nk_dots_symmetric_e4m3_diamond,
                                   nk_angular_through_f32_from_dot_haswell_, nk_dots_sumsq_e4m3_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_)
nk_define_dots_normalized_entries_(euclidean, e4m3, diamond, nk_e4m3_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e4m3_diamond, nk_dots_symmetric_e4m3_diamond,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_sumsq_e4m3_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_normalized_entries_(angular, e5m2, diamond, nk_e5m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_diamond, nk_dots_symmetric_e5m2_diamond,
                                   nk_angular_through_f32_from_dot_haswell_, nk_dots_sumsq_e5m2_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_)
nk_define_dots_normalized_entries_(euclidean, e5m2, diamond, nk_e5m2_t, nk_f32_t, nk_f32_t, nk_f32_t, nk_b128_vec_t,
                                   nk_dots_packed_e5m2_diamond, nk_dots_symmetric_e5m2_diamond,
                                   nk_euclidean_through_f32_from_dot_haswell_, nk_dots_sumsq_e5m2_skylake_,
                                   nk_load_b128_haswell_, nk_partial_load_b32x4_skylake_, nk_store_b128_haswell_,
                                   nk_partial_store_b32x4_skylake_)
#endif

/*  Block-scaled distances finish in the scaled kernels' epilogue, from relative dots and norms */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_entries_(angulars, nvfp4, diamond, nk_f32_t, nk_angulars_packed_nvfp4_diamond_,
                        nk_angulars_symmetric_nvfp4_diamond_)
nk_define_dots_entries_(euclideans, nvfp4, diamond, nk_f32_t, nk_euclideans_packed_nvfp4_diamond_,
                        nk_euclideans_symmetric_nvfp4_diamond_)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_entries_(angulars, mxfp4, diamond, nk_f32_t, nk_angulars_packed_mxfp4_diamond_,
                        nk_angulars_symmetric_mxfp4_diamond_)
nk_define_dots_entries_(euclideans, mxfp4, diamond, nk_f32_t, nk_euclideans_packed_mxfp4_diamond_,
                        nk_euclideans_symmetric_mxfp4_diamond_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_entries_(angulars, mxfp6e2m3, diamond, nk_f32_t, nk_angulars_packed_mxfp6e2m3_diamond_,
                        nk_angulars_symmetric_mxfp6e2m3_diamond_)
nk_define_dots_entries_(euclideans, mxfp6e2m3, diamond, nk_f32_t, nk_euclideans_packed_mxfp6e2m3_diamond_,
                        nk_euclideans_symmetric_mxfp6e2m3_diamond_)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_SPATIALS
#endif // NUMKONG_TARGET_DIAMOND

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_DIAMOND_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIALS_DIAMOND_H
