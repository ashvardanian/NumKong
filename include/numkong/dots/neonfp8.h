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

#include "numkong/dots/serial.h" // `nk_define_cross_pack_size_`
#include "numkong/dots/neon.h" // `nk_dots_reduce_sumsq_e4m3_neon_`
#include "numkong/cast/neon.h" // `nk_load_b128_neon_`, `nk_store_b128_neon_`
#include "numkong/dot/neonfp8.h" // `nk_load_scaled_e4m3x32_neonfp8_`, `nk_dot_scaled_e4m3x32_update_neonfp8`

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
nk_define_cross_scaled_exact_(mxfp8e4m3, neonfp8, nk_e4m3_load_f32_serial_, nk_e4m3_load_f32_serial_,
                              nk_ue8m0_split_serial_,
                              /*block_size=*/32)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_scaled_exact_(mxfp8e5m2, neonfp8, nk_e5m2_load_f32_serial_, nk_e5m2_load_f32_serial_,
                              nk_ue8m0_split_serial_,
                              /*block_size=*/32)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_scaled_exact_(mxfp6e2m3, neonfp8, nk_e2m3_load_f32_serial_, nk_e4m3_load_f32_serial_,
                              nk_ue8m0_split_serial_,
                              /*block_size=*/32)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_scaled_exact_(mxfp6e3m2, neonfp8, nk_e3m2_load_f32_serial_, nk_e5m2_load_f32_serial_,
                              nk_ue8m0_split_serial_,
                              /*block_size=*/32)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_cross_pack_rows_(dots, e4m3, neonfp8, e4m3, e4m3, nk_b128_vec_t, nk_load_b128_neon_,
                           nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e4m3, neonfp8, e4m3, e4m3, f32, nk_b128_vec_t, nk_dot_e4m3x16_state_neonfp8_t,
                             nk_b128_vec_t, nk_dot_e4m3x16_init_neonfp8, nk_load_b128_neon_,
                             nk_partial_load_b8x16_neon_, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                             nk_dot_e4m3x16_update_neonfp8, nk_dot_e4m3x16_finalize_neonfp8, nk_store_b128_neon_,
                             nk_partial_store_b32x4_neon_, 16, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_rows_(dots, e5m2, neonfp8, e5m2, e5m2, nk_b128_vec_t, nk_load_b128_neon_,
                           nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e5m2, neonfp8, e5m2, e5m2, f32, nk_b128_vec_t, nk_dot_e5m2x16_state_neonfp8_t,
                             nk_b128_vec_t, nk_dot_e5m2x16_init_neonfp8, nk_load_b128_neon_,
                             nk_partial_load_b8x16_neon_, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                             nk_dot_e5m2x16_update_neonfp8, nk_dot_e5m2x16_finalize_neonfp8, nk_store_b128_neon_,
                             nk_partial_store_b32x4_neon_, 16, 1)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_rows_(dots, e2m3, neonfp8, e2m3, e2m3, nk_b128_vec_t, nk_load_e2m3x16_to_e4m3x16_neonfp8_,
                           nk_partial_load_e2m3x16_to_e4m3x16_neonfp8_, nk_store_b128_neon_,
                           nk_partial_store_b8x16_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e2m3, neonfp8, e2m3, e2m3, f32, nk_b128_vec_t, nk_dot_e4m3x16_state_neonfp8_t,
                             nk_b128_vec_t, nk_dot_e4m3x16_init_neonfp8, nk_load_e2m3x16_to_e4m3x16_neonfp8_,
                             nk_partial_load_e2m3x16_to_e4m3x16_neonfp8_, nk_load_b128_neon_,
                             nk_partial_load_b8x16_neon_, nk_dot_e4m3x16_update_neonfp8,
                             nk_dot_e4m3x16_finalize_neonfp8, nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 16, 1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_pack_rows_(dots, e2m1, neonfp8, e2m1x2, e2m1x2, nk_b128_vec_t, nk_load_b128_neon_,
                           nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e2m1, neonfp8, e2m1x2, e2m1x2, f32, nk_b128_vec_t, nk_dot_e2m1x32_state_neonfp8_t,
                             nk_b128_vec_t, nk_dot_e2m1x32_init_neonfp8, nk_load_b128_neon_,
                             nk_partial_load_b4x32_neon_, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                             nk_dot_e2m1x32_update_neonfp8, nk_dot_e2m1x32_finalize_neonfp8, nk_store_b128_neon_,
                             nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_rows_(dots, e3m2, neonfp8, e3m2, e3m2, nk_b128_vec_t, nk_load_e3m2x16_to_e5m2x16_neonfp8_,
                           nk_partial_load_e3m2x16_to_e5m2x16_neonfp8_, nk_store_b128_neon_,
                           nk_partial_store_b8x16_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e3m2, neonfp8, e3m2, e3m2, f32, nk_b128_vec_t, nk_dot_e5m2x16_state_neonfp8_t,
                             nk_b128_vec_t, nk_dot_e5m2x16_init_neonfp8, nk_load_e3m2x16_to_e5m2x16_neonfp8_,
                             nk_partial_load_e3m2x16_to_e5m2x16_neonfp8_, nk_load_b128_neon_,
                             nk_partial_load_b8x16_neon_, nk_dot_e5m2x16_update_neonfp8,
                             nk_dot_e5m2x16_finalize_neonfp8, nk_store_b128_neon_, nk_partial_store_b32x4_neon_, 16, 1)
#endif

#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_rows_(dots, mxfp8e4m3, neonfp8, e4m3, e4m3, nk_b128_vec_t, nk_load_b128_neon_,
                           nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp8e4m3, neonfp8, e4m3, nk_dot_scaled_e4m3x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e4m3x32_neonfp8_, nk_dot_scaled_e4m3x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e4m3_neonfp8_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/0, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_rows_(dots, mxfp8e5m2, neonfp8, e5m2, e5m2, nk_b128_vec_t, nk_load_b128_neon_,
                           nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp8e5m2, neonfp8, e5m2, nk_dot_scaled_e5m2x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e5m2x32_neonfp8_, nk_dot_scaled_e5m2x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp8e5m2_neonfp8_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/0, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_rows_(dots, mxfp6e2m3, neonfp8, e2m3, e4m3, nk_b128_vec_t, nk_load_e2m3x16_to_e4m3x16_neonfp8_,
                           nk_partial_load_e2m3x16_to_e4m3x16_neonfp8_, nk_store_b128_neon_,
                           nk_partial_store_b8x16_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp6e2m3, neonfp8, e4m3, nk_dot_scaled_e4m3x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e4m3x32_neonfp8_, nk_dot_scaled_e4m3x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_neonfp8_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/0, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
                                    /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_rows_(dots, mxfp6e3m2, neonfp8, e3m2, e5m2, nk_b128_vec_t, nk_load_e3m2x16_to_e5m2x16_neonfp8_,
                           nk_partial_load_e3m2x16_to_e5m2x16_neonfp8_, nk_store_b128_neon_,
                           nk_partial_store_b8x16_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp6e3m2, neonfp8, e5m2, nk_dot_scaled_e5m2x32_operand_neonfp8_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e5m2x32_neonfp8_, nk_dot_scaled_e5m2x32_update_neonfp8,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp6e3m2_neonfp8_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/0, /*prepare_norms=*/0, /*depth_simd_dimensions=*/32,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/2,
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
nk_define_cross_pack_size_(dots, e4m3, neonfp8, e4m3, e4m3, f32, 16, 1, 1)
nk_define_cross_packed_shape_(dots, e4m3, neonfp8)
nk_define_cross_pack_(dots, e4m3, neonfp8, e4m3, e4m3, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e4m3_neon_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e4m3, neonfp8, e4m3, f32, nk_b128_vec_t, nk_dot_e4m3x16_state_neonfp8_t, nk_b128_vec_t,
                           nk_dot_e4m3x16_init_neonfp8, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                           nk_dot_e4m3x16_update_neonfp8, nk_dot_e4m3x16_finalize_neonfp8, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_, 16, 1)
nk_define_cross_packed_(dots, e4m3, neonfp8, e4m3, f32, 16, 1)
#endif

#if NUMKONG_DTYPE_E5M2
nk_define_cross_pack_size_(dots, e5m2, neonfp8, e5m2, e5m2, f32, 16, 1, 1)
nk_define_cross_packed_shape_(dots, e5m2, neonfp8)
nk_define_cross_pack_(dots, e5m2, neonfp8, e5m2, e5m2, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e5m2_neon_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e5m2, neonfp8, e5m2, f32, nk_b128_vec_t, nk_dot_e5m2x16_state_neonfp8_t, nk_b128_vec_t,
                           nk_dot_e5m2x16_init_neonfp8, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                           nk_dot_e5m2x16_update_neonfp8, nk_dot_e5m2x16_finalize_neonfp8, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_, 16, 1)
nk_define_cross_packed_(dots, e5m2, neonfp8, e5m2, f32, 16, 1)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_size_(dots, e2m3, neonfp8, e2m3, e2m3, f32, 16, 1, 1)
nk_define_cross_packed_shape_(dots, e2m3, neonfp8)

/** Packs hold E4M3 codes, so only A rows recode inside the packed product. */
nk_define_cross_pack_(dots, e2m3, neonfp8, e2m3, e2m3, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m3_neon_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e2m3, neonfp8, e2m3, f32, nk_b128_vec_t, nk_dot_e2m3x16_state_neonfp8_t, nk_b128_vec_t,
                           nk_dot_e2m3x16_init_neonfp8, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                           nk_dot_e2m3x16_update_neonfp8, nk_dot_e2m3x16_finalize_neonfp8, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_, 16, 1)
nk_define_cross_packed_(dots, e2m3, neonfp8, e2m3, f32, 16, 1)
#endif

#if NUMKONG_DTYPE_E2M1
/* E2M1: depth_simd_dimensions=32 (16 bytes = 32 nibbles = NEON register width) */
nk_define_cross_pack_size_(dots, e2m1, neonfp8, e2m1x2, e2m1x2, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e2m1, neonfp8)
nk_define_cross_pack_(dots, e2m1, neonfp8, e2m1x2, e2m1x2, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m1_serial_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e2m1, neonfp8, e2m1x2, f32, nk_b128_vec_t, nk_dot_e2m1x32_state_neonfp8_t,
                           nk_b128_vec_t, nk_dot_e2m1x32_init_neonfp8, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                           nk_dot_e2m1x32_update_neonfp8, nk_dot_e2m1x32_finalize_neonfp8, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, e2m1, neonfp8, e2m1x2, f32, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_size_(dots, e3m2, neonfp8, e3m2, e3m2, f32, 16, 1, 1)
nk_define_cross_packed_shape_(dots, e3m2, neonfp8)

/** Packs hold E5M2 codes, so only A rows recode inside the packed product. */
nk_define_cross_pack_(dots, e3m2, neonfp8, e3m2, e3m2, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e3m2_neon_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e3m2, neonfp8, e3m2, f32, nk_b128_vec_t, nk_dot_e3m2x16_state_neonfp8_t, nk_b128_vec_t,
                           nk_dot_e3m2x16_init_neonfp8, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                           nk_dot_e3m2x16_update_neonfp8, nk_dot_e3m2x16_finalize_neonfp8, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_, 16, 1)
nk_define_cross_packed_(dots, e3m2, neonfp8, e3m2, f32, 16, 1)
#endif

/*  MX blocks of 32: B packs keep FP8 codes, FP6 ones recoded to FP8 once at pack time and A panels
 *  once per chunk, with one rebased scale byte per block; FDOT sums each block and one F32 flush
 *  applies the scales */
#if NUMKONG_DTYPE_MXFP8E4M3
nk_define_cross_pack_size_(dots, mxfp8e4m3, neonfp8, e4m3, e4m3, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp8e4m3, neonfp8)
nk_define_cross_pack_(dots, mxfp8e4m3, neonfp8, e4m3, e4m3, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e4m3_neon_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp8e4m3, neonfp8, e4m3, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp8e4m3, neonfp8, e4m3, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP8E5M2
nk_define_cross_pack_size_(dots, mxfp8e5m2, neonfp8, e5m2, e5m2, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp8e5m2, neonfp8)
nk_define_cross_pack_(dots, mxfp8e5m2, neonfp8, e5m2, e5m2, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e5m2_neon_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp8e5m2, neonfp8, e5m2, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp8e5m2, neonfp8, e5m2, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_size_(dots, mxfp6e2m3, neonfp8, e2m3, e4m3, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp6e2m3, neonfp8)
nk_define_cross_pack_(dots, mxfp6e2m3, neonfp8, e2m3, e4m3, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m3_neon_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp6e2m3, neonfp8, e4m3, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp6e2m3, neonfp8, e4m3, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP6E3M2
nk_define_cross_pack_size_(dots, mxfp6e3m2, neonfp8, e3m2, e5m2, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp6e3m2, neonfp8)
nk_define_cross_pack_(dots, mxfp6e3m2, neonfp8, e3m2, e5m2, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e3m2_neon_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp6e3m2, neonfp8, e5m2, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp6e3m2, neonfp8, e5m2, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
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
