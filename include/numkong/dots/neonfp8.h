/**
 *  @file include/numkong/dots/neonfp8.h
 *  @author Ash Vardanian
 *  @date March 23, 2026
 *  @brief SIMD-accelerated Batched Dot Products for NEON FP8DOT4.
 *
 *  @sa c/numkong/dots.h
 *
 *  Uses FDOT, FEAT_FP8DOT4, for native FP8 4-way dot products accumulating into FP32. Each FDOT
 *  processes 16 FP8 elements, a 128-bit register, into 4 FP32 accumulators.
 */
#ifndef NUMKONG_DOTS_NEONFP8_H
#define NUMKONG_DOTS_NEONFP8_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONFP8_

#include "numkong/dots/serial.h" // `nk_define_dots_pack_`
#include "numkong/dots/neon.h"   // `nk_dots_sumsq_e4m3_neon_`
#include "numkong/cast/neon.h" // `nk_load_b128_neon_`, `nk_store_b128_neon_`
#include "numkong/dot/neonfp8.h" // `nk_load_scaled_e4m3x32_neonfp8_`, `nk_dot_update_scaled_e4m3x32_neonfp8`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E2M1 || NUMKONG_DTYPE_E3M2 || \
    NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2 || NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd+fp8dot4"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd+fp8dot4")
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e4m3_neonfp8_, nk_mxfp8e4m3_k, nk_e4m3_load_f32_serial_,
                                       nk_e4m3_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp8e5m2_neonfp8_, nk_mxfp8e5m2_k, nk_e5m2_load_f32_serial_,
                                       nk_e5m2_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e2m3_neonfp8_, nk_mxfp6e2m3_k, nk_e2m3_load_f32_serial_,
                                       nk_e4m3_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_recompute_block_scaled_(nk_dots_recompute_mxfp6e3m2_neonfp8_, nk_mxfp6e3m2_k, nk_e3m2_load_f32_serial_,
                                       nk_e5m2_load_f32_serial_, nk_ue8m0_split_serial_, /*block_size=*/32)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dots_pack_(nk_dots_pack_e4m3_neonfp8_, nk_e4m3_k, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e4m3_neon_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e4m3_neonfp8_, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e4m3x16_neonfp8_t, nk_b128_vec_t, nk_dot_init_e4m3x16_neonfp8, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                     nk_dot_update_e4m3x16_neonfp8, nk_dot_finalize_e4m3x16_neonfp8, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e4m3_neonfp8_, nk_dots_tile_e4m3_neonfp8_, nk_e4m3_t, nk_e4m3_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e4m3_neonfp8_, nk_dots_tile_e4m3_neonfp8_, nk_dots_sums_none_serial_,
                          nk_e4m3_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_(nk_dots_pack_e5m2_neonfp8_, nk_e5m2_k, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e5m2_neon_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e5m2_neonfp8_, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e5m2x16_neonfp8_t, nk_b128_vec_t, nk_dot_init_e5m2x16_neonfp8, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                     nk_dot_update_e5m2x16_neonfp8, nk_dot_finalize_e5m2x16_neonfp8, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e5m2_neonfp8_, nk_dots_tile_e5m2_neonfp8_, nk_e5m2_t, nk_e5m2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e5m2_neonfp8_, nk_dots_tile_e5m2_neonfp8_, nk_dots_sums_none_serial_,
                          nk_e5m2_t, nk_f32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_(nk_dots_pack_e2m3_neonfp8_, nk_e2m3_k, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e2m3x16_to_e4m3x16_neonfp8_, nk_partial_load_e2m3x16_to_e4m3x16_neonfp8_,
                     nk_store_b128_neon_, nk_partial_store_b8x16_neon_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e2m3_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e2m3_neonfp8_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e4m3x16_neonfp8_t, nk_b128_vec_t, nk_dot_init_e4m3x16_neonfp8,
                     nk_load_e2m3x16_to_e4m3x16_neonfp8_, nk_partial_load_e2m3x16_to_e4m3x16_neonfp8_,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_dot_update_e4m3x16_neonfp8,
                     nk_dot_finalize_e4m3x16_neonfp8, nk_store_b128_neon_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e2m3_neonfp8_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e2m3x16_neonfp8_t, nk_b128_vec_t, nk_dot_init_e2m3x16_neonfp8, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                     nk_dot_update_e2m3x16_neonfp8, nk_dot_finalize_e2m3x16_neonfp8, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e2m3_neonfp8_, nk_dots_tile_e2m3_neonfp8_, nk_e2m3_t, nk_e2m3_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m3_neonfp8_, nk_dots_tile_symmetric_e2m3_neonfp8_,
                          nk_dots_sums_none_serial_, nk_e2m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_(nk_dots_pack_e2m1_neonfp8_, nk_e2m1_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_e2m1_neonfp8_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e2m1x32_neonfp8_t, nk_b128_vec_t, nk_dot_init_e2m1x32_neonfp8, nk_load_b128_neon_,
                     nk_partial_load_b4x32_neon_, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                     nk_dot_update_e2m1x32_neonfp8, nk_dot_finalize_e2m1x32_neonfp8, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_e2m1_neonfp8_, nk_dots_tile_e2m1_neonfp8_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m1_neonfp8_, nk_dots_tile_e2m1_neonfp8_, nk_dots_sums_none_serial_,
                          nk_e2m1x2_t, nk_f32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_(nk_dots_pack_e3m2_neonfp8_, nk_e3m2_k, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e3m2x16_to_e5m2x16_neonfp8_, nk_partial_load_e3m2x16_to_e5m2x16_neonfp8_,
                     nk_store_b128_neon_, nk_partial_store_b8x16_neon_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e3m2_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e3m2_neonfp8_, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e5m2x16_neonfp8_t, nk_b128_vec_t, nk_dot_init_e5m2x16_neonfp8,
                     nk_load_e3m2x16_to_e5m2x16_neonfp8_, nk_partial_load_e3m2x16_to_e5m2x16_neonfp8_,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_dot_update_e5m2x16_neonfp8,
                     nk_dot_finalize_e5m2x16_neonfp8, nk_store_b128_neon_, /*depth_simd_dimensions=*/16,
                     /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e3m2_neonfp8_, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e3m2x16_neonfp8_t, nk_b128_vec_t, nk_dot_init_e3m2x16_neonfp8, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                     nk_dot_update_e3m2x16_neonfp8, nk_dot_finalize_e3m2x16_neonfp8, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e3m2_neonfp8_, nk_dots_tile_e3m2_neonfp8_, nk_e3m2_t, nk_e3m2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e3m2_neonfp8_, nk_dots_tile_symmetric_e3m2_neonfp8_,
                          nk_dots_sums_none_serial_, nk_e3m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_(nk_dots_pack_mxfp8e4m3_neonfp8_, nk_mxfp8e4m3_k, nk_e4m3_t, nk_e4m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e4m3_neon_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e4m3_neonfp8_, nk_e4m3_t, nk_dot_operand_scaled_e4m3x32_neonfp8_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e4m3x32_neonfp8_, nk_dot_update_scaled_e4m3x32_neonfp8,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e4m3_neonfp8_, nk_e4m3_t, nk_dot_operand_scaled_e4m3x32_neonfp8_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e4m3x32_neonfp8_, nk_dot_update_scaled_e4m3x32_neonfp8,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e4m3_neonfp8_, nk_dots_pack_mxfp8e4m3_neonfp8_,
                                    nk_dots_tile_mxfp8e4m3_neonfp8_, nk_dots_sumsq_mxfp8e4m3_neonfp8_,
                                    nk_dots_recompute_mxfp8e4m3_neonfp8_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k,
                                    nk_mxfp8e4m3_cref_t, nk_e4m3_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e4m3_neonfp8_, nk_dots_pack_mxfp8e4m3_neonfp8_,
                                       nk_dots_tile_mxfp8e4m3_neonfp8_, nk_dots_sumsq_mxfp8e4m3_neonfp8_,
                                       nk_dots_recompute_mxfp8e4m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e4m3_k, nk_mxfp8e4m3_cref_t, nk_e4m3_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_(nk_dots_pack_mxfp8e5m2_neonfp8_, nk_mxfp8e5m2_k, nk_e5m2_t, nk_e5m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_rebased_ue8m0_serial_, nk_dots_sumsq_e5m2_neon_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp8e5m2_neonfp8_, nk_e5m2_t, nk_dot_operand_scaled_e5m2x32_neonfp8_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e5m2x32_neonfp8_, nk_dot_update_scaled_e5m2x32_neonfp8,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp8e5m2_neonfp8_, nk_e5m2_t, nk_dot_operand_scaled_e5m2x32_neonfp8_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e5m2x32_neonfp8_, nk_dot_update_scaled_e5m2x32_neonfp8,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp8e5m2_neonfp8_, nk_dots_pack_mxfp8e5m2_neonfp8_,
                                    nk_dots_tile_mxfp8e5m2_neonfp8_, nk_dots_sumsq_mxfp8e5m2_neonfp8_,
                                    nk_dots_recompute_mxfp8e5m2_neonfp8_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k,
                                    nk_mxfp8e5m2_cref_t, nk_e5m2_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp8e5m2_neonfp8_, nk_dots_pack_mxfp8e5m2_neonfp8_,
                                       nk_dots_tile_mxfp8e5m2_neonfp8_, nk_dots_sumsq_mxfp8e5m2_neonfp8_,
                                       nk_dots_recompute_mxfp8e5m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp8e5m2_k, nk_mxfp8e5m2_cref_t, nk_e5m2_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_neonfp8_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_e4m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e2m3x16_to_e4m3x16_neonfp8_, nk_partial_load_e2m3x16_to_e4m3x16_neonfp8_,
                     nk_store_b128_neon_, nk_partial_store_b8x16_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m3_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_neonfp8_, nk_e4m3_t, nk_dot_operand_scaled_e4m3x32_neonfp8_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e4m3x32_neonfp8_, nk_dot_update_scaled_e4m3x32_neonfp8,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_neonfp8_, nk_e4m3_t, nk_dot_operand_scaled_e4m3x32_neonfp8_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e4m3x32_neonfp8_, nk_dot_update_scaled_e4m3x32_neonfp8,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_neonfp8_, nk_dots_pack_mxfp6e2m3_neonfp8_,
                                    nk_dots_tile_mxfp6e2m3_neonfp8_, nk_dots_sumsq_mxfp6e2m3_neonfp8_,
                                    nk_dots_recompute_mxfp6e2m3_neonfp8_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_e4m3_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_neonfp8_, nk_dots_pack_mxfp6e2m3_neonfp8_,
                                       nk_dots_tile_mxfp6e2m3_neonfp8_, nk_dots_sumsq_mxfp6e2m3_neonfp8_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_e4m3_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_(nk_dots_pack_mxfp6e3m2_neonfp8_, nk_mxfp6e3m2_k, nk_e3m2_t, nk_e5m2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e3m2x16_to_e5m2x16_neonfp8_, nk_partial_load_e3m2x16_to_e5m2x16_neonfp8_,
                     nk_store_b128_neon_, nk_partial_store_b8x16_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e3m2_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e3m2_neonfp8_, nk_e5m2_t, nk_dot_operand_scaled_e5m2x32_neonfp8_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e5m2x32_neonfp8_, nk_dot_update_scaled_e5m2x32_neonfp8,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e3m2_neonfp8_, nk_e5m2_t, nk_dot_operand_scaled_e5m2x32_neonfp8_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e5m2x32_neonfp8_, nk_dot_update_scaled_e5m2x32_neonfp8,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/32)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e3m2_neonfp8_, nk_dots_pack_mxfp6e3m2_neonfp8_,
                                    nk_dots_tile_mxfp6e3m2_neonfp8_, nk_dots_sumsq_mxfp6e3m2_neonfp8_,
                                    nk_dots_recompute_mxfp6e3m2_neonfp8_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k,
                                    nk_mxfp6e3m2_cref_t, nk_e5m2_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e3m2_neonfp8_, nk_dots_pack_mxfp6e3m2_neonfp8_,
                                       nk_dots_tile_mxfp6e3m2_neonfp8_, nk_dots_sumsq_mxfp6e3m2_neonfp8_,
                                       nk_dots_recompute_mxfp6e3m2_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e3m2_k, nk_mxfp6e3m2_cref_t, nk_e5m2_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_NEONFP8 // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_DOTS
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
nk_define_dots_pack_entries_(e4m3, neonfp8, nk_e4m3_t, nk_f32_t, nk_dots_pack_e4m3_neonfp8_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e4m3, neonfp8, nk_f32_t, nk_dots_packed_e4m3_neonfp8_, nk_dots_symmetric_e4m3_neonfp8_)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_dots_pack_entries_(e5m2, neonfp8, nk_e5m2_t, nk_f32_t, nk_dots_pack_e5m2_neonfp8_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e5m2, neonfp8, nk_f32_t, nk_dots_packed_e5m2_neonfp8_, nk_dots_symmetric_e5m2_neonfp8_)
#endif

#if NUMKONG_DTYPE_E2M3

/** Packs hold E4M3 codes, so only A rows recode inside the packed product. */
nk_define_dots_pack_entries_(e2m3, neonfp8, nk_e2m3_t, nk_f32_t, nk_dots_pack_e2m3_neonfp8_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m3, neonfp8, nk_f32_t, nk_dots_packed_e2m3_neonfp8_, nk_dots_symmetric_e2m3_neonfp8_)
#endif

#if NUMKONG_DTYPE_E2M1
/* E2M1: depth_simd_dimensions=32 (16 bytes = 32 nibbles = NEON register width) */
nk_define_dots_pack_entries_(e2m1, neonfp8, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_e2m1_neonfp8_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m1, neonfp8, nk_f32_t, nk_dots_packed_e2m1_neonfp8_, nk_dots_symmetric_e2m1_neonfp8_)
#endif

#if NUMKONG_DTYPE_E3M2

/** Packs hold E5M2 codes, so only A rows recode inside the packed product. */
nk_define_dots_pack_entries_(e3m2, neonfp8, nk_e3m2_t, nk_f32_t, nk_dots_pack_e3m2_neonfp8_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e3m2, neonfp8, nk_f32_t, nk_dots_packed_e3m2_neonfp8_, nk_dots_symmetric_e3m2_neonfp8_)
#endif

/*  MX blocks of 32: B packs keep FP8 codes, FP6 ones recoded to FP8 once at pack time and A panels
 *  once per chunk, with one rebased scale byte per block; FDOT sums each block and one F32 flush
 *  applies the scales */
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_dots_pack_entries_(mxfp8e4m3, neonfp8, nk_e4m3_t, nk_f32_t, nk_dots_pack_mxfp8e4m3_neonfp8_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e4m3, neonfp8, nk_f32_t, nk_dots_packed_mxfp8e4m3_neonfp8_,
                        nk_dots_symmetric_mxfp8e4m3_neonfp8_)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_dots_pack_entries_(mxfp8e5m2, neonfp8, nk_e5m2_t, nk_f32_t, nk_dots_pack_mxfp8e5m2_neonfp8_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp8e5m2, neonfp8, nk_f32_t, nk_dots_packed_mxfp8e5m2_neonfp8_,
                        nk_dots_symmetric_mxfp8e5m2_neonfp8_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, neonfp8, nk_e4m3_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_neonfp8_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, neonfp8, nk_f32_t, nk_dots_packed_mxfp6e2m3_neonfp8_,
                        nk_dots_symmetric_mxfp6e2m3_neonfp8_)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_dots_pack_entries_(mxfp6e3m2, neonfp8, nk_e5m2_t, nk_f32_t, nk_dots_pack_mxfp6e3m2_neonfp8_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e3m2, neonfp8, nk_f32_t, nk_dots_packed_mxfp6e3m2_neonfp8_,
                        nk_dots_symmetric_mxfp6e3m2_neonfp8_)
#endif

#if NUMKONG_DTYPE_E4M3 || NUMKONG_DTYPE_E5M2 || NUMKONG_DTYPE_E2M3 || NUMKONG_DTYPE_E3M2 || NUMKONG_DTYPE_E2M1 || \
    NUMKONG_DTYPE_MXFP6E2M3 || NUMKONG_DTYPE_MXFP6E3M2 || NUMKONG_DTYPE_MXFP8E4M3 || NUMKONG_DTYPE_MXFP8E5M2
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif
#endif // NUMKONG_FAMILY_DOTS
#endif // NUMKONG_TARGET_NEONFP8

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONFP8_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOTS_NEONFP8_H
