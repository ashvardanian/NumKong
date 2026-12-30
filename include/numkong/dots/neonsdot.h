/**
 *  @file include/numkong/dots/neonsdot.h
 *  @author Ash Vardanian
 *  @date September 14, 2024
 *  @brief SIMD-accelerated Batched Dot Products for NEON SDOT.
 *
 *  @sa c/numkong/dots.h
 */
#ifndef NUMKONG_DOTS_NEONSDOT_H
#define NUMKONG_DOTS_NEONSDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONSDOT_

#include "numkong/dots/serial.h" // `nk_dots_pack_scales_bytes_serial_`, `nk_define_dots_pack_`
#include "numkong/dots/neon.h"   // `nk_dots_recompute_nvfp4_neon_`
#include "numkong/cast/neon.h" // `nk_load_b128_neon_`, `nk_store_b128_neon_`
#include "numkong/dot/neonsdot.h"    // `nk_dot_state_i8x16_neonsdot_t`
#include "numkong/reduce/neonsdot.h" // `nk_reduce_moments_chunked_i8_neonsdot_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif

#pragma region Norms

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i8_neonsdot_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_reduce_moments_chunked_i8_neonsdot_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u8_neonsdot_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_reduce_moments_chunked_u8_neonsdot_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_i4_neonsdot_(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i4_neonsdot_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_sumsq_u4_neonsdot_(nk_u4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u4_neonsdot_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_sumsq_e2m3_neonsdot_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e2m3_neonsdot_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

#pragma endregion Norms

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_I8
nk_define_dots_pack_(nk_dots_pack_i8_neonsdot_, nk_i8_k, nk_i8_t, nk_i8_t, nk_u32_t, nk_b128_vec_t, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_i8_neonsdot_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_i8_neonsdot_, nk_i8_t, nk_i8_t, nk_i32_t, nk_b128_vec_t,
                     nk_dot_state_i8x16_neonsdot_t, nk_b128_vec_t, nk_dot_init_i8x16_neonsdot, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                     nk_dot_update_i8x16_neonsdot, nk_dot_finalize_i8x16_neonsdot, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_i8_neonsdot_, nk_dots_tile_i8_neonsdot_, nk_i8_t, nk_i8_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i8_neonsdot_, nk_dots_tile_i8_neonsdot_, nk_dots_sums_none_serial_, nk_i8_t,
                          nk_i32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U8
nk_define_dots_pack_(nk_dots_pack_u8_neonsdot_, nk_u8_k, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u8_neonsdot_, /*simd_width=*/16,
                     /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_u8_neonsdot_, nk_u8_t, nk_u8_t, nk_u32_t, nk_b128_vec_t,
                     nk_dot_state_u8x16_neonsdot_t, nk_b128_vec_t, nk_dot_init_u8x16_neonsdot, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                     nk_dot_update_u8x16_neonsdot, nk_dot_finalize_u8x16_neonsdot, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_u8_neonsdot_, nk_dots_tile_u8_neonsdot_, nk_u8_t, nk_u8_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u8_neonsdot_, nk_dots_tile_u8_neonsdot_, nk_dots_sums_none_serial_, nk_u8_t,
                          nk_u32_t, /*dimensions_per_value=*/1, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_I4
nk_define_dots_pack_(nk_dots_pack_i4_neonsdot_, nk_i4_k, nk_i4x2_t, nk_i4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_i4_neonsdot_, /*simd_width=*/16,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_i4_neonsdot_, nk_i4x2_t, nk_i4x2_t, nk_i32_t, nk_b128_vec_t,
                     nk_dot_state_i4x32_neonsdot_t, nk_b128_vec_t, nk_dot_init_i4x32_neonsdot, nk_load_b128_neon_,
                     nk_partial_load_b4x32_neon_, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                     nk_dot_update_i4x32_neonsdot, nk_dot_finalize_i4x32_neonsdot, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_i4_neonsdot_, nk_dots_tile_i4_neonsdot_, nk_i4x2_t, nk_i4x2_t, nk_i32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_i4_neonsdot_, nk_dots_tile_i4_neonsdot_, nk_dots_sums_none_serial_,
                          nk_i4x2_t, nk_i32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_U4
nk_define_dots_pack_(nk_dots_pack_u4_neonsdot_, nk_u4_k, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_u4_neonsdot_, /*simd_width=*/16,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_u4_neonsdot_, nk_u4x2_t, nk_u4x2_t, nk_u32_t, nk_b128_vec_t,
                     nk_dot_state_u4x32_neonsdot_t, nk_b128_vec_t, nk_dot_init_u4x32_neonsdot, nk_load_b128_neon_,
                     nk_partial_load_b4x32_neon_, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                     nk_dot_update_u4x32_neonsdot, nk_dot_finalize_u4x32_neonsdot, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_u4_neonsdot_, nk_dots_tile_u4_neonsdot_, nk_u4x2_t, nk_u4x2_t, nk_u32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_u4_neonsdot_, nk_dots_tile_u4_neonsdot_, nk_dots_sums_none_serial_,
                          nk_u4x2_t, nk_u32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_(nk_dots_pack_e2m3_neonsdot_, nk_e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_e2m3x16_to_i8x16_neonsdot_, nk_partial_load_e2m3x16_to_i8x16_neonsdot_,
                     nk_store_b128_neon_, nk_partial_store_b8x16_neon_, nk_dots_pack_scales_bytes_serial_,
                     nk_dots_sumsq_e2m3_neonsdot_, /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e2m3_neonsdot_, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e2m3x16_neonsdot_t, nk_b128_vec_t, nk_dot_init_e2m3x16_neonsdot,
                     nk_load_e2m3x16_to_i8x16_neonsdot_, nk_partial_load_e2m3x16_to_i8x16_neonsdot_, nk_load_b128_neon_,
                     nk_partial_load_b8x16_neon_, nk_dot_update_e2m3x16_neonsdot, nk_dot_finalize_e2m3x16_neonsdot,
                     nk_store_b128_neon_, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e2m3_neonsdot_, nk_e2m3_t, nk_e2m3_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e2m3x16_neonsdot_t, nk_b128_vec_t, nk_dot_init_e2m3x16_neonsdot,
                     nk_load_e2m3x16_to_i8x16_neonsdot_, nk_partial_load_e2m3x16_to_i8x16_neonsdot_,
                     nk_load_e2m3x16_to_i8x16_neonsdot_, nk_partial_load_e2m3x16_to_i8x16_neonsdot_,
                     nk_dot_update_e2m3x16_neonsdot, nk_dot_finalize_e2m3x16_neonsdot, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e2m3_neonsdot_, nk_dots_tile_e2m3_neonsdot_, nk_e2m3_t, nk_i8_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m3_neonsdot_, nk_dots_tile_symmetric_e2m3_neonsdot_,
                          nk_dots_sums_none_serial_, nk_e2m3_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_dots_pack_(nk_dots_pack_e2m1_neonsdot_, nk_e2m1_k, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                     nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_, /*simd_width=*/16,
                     /*dimensions_per_value=*/2)

nk_define_dots_tile_(nk_dots_tile_e2m1_neonsdot_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t, nk_b128_vec_t,
                     nk_dot_state_e2m1x32_neonsdot_t, nk_b128_vec_t, nk_dot_init_e2m1x32_neonsdot, nk_load_b128_neon_,
                     nk_partial_load_b4x32_neon_, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                     nk_dot_update_e2m1x32_neonsdot, nk_dot_finalize_e2m1x32_neonsdot, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_dots_packed_(nk_dots_packed_e2m1_neonsdot_, nk_dots_tile_e2m1_neonsdot_, nk_e2m1x2_t, nk_e2m1x2_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e2m1_neonsdot_, nk_dots_tile_e2m1_neonsdot_, nk_dots_sums_none_serial_,
                          nk_e2m1x2_t, nk_f32_t, /*dimensions_per_value=*/2, /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_(nk_dots_pack_e3m2_neonsdot_, nk_e3m2_k, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_load_e3m2x16_to_i16x16_neon_, nk_partial_load_e3m2x16_to_i16x16_neon_, nk_store_b256_neon_,
                     nk_partial_store_b16x16_neon_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e3m2_neon_,
                     /*simd_width=*/16, /*dimensions_per_value=*/1)

nk_define_dots_tile_(nk_dots_tile_e3m2_neonsdot_, nk_e3m2_t, nk_i16_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e3m2x16_neonsdot_t, nk_b128_vec_t, nk_dot_init_e3m2x16_neonsdot,
                     nk_load_e3m2x16_to_i16x16_neon_, nk_partial_load_e3m2x16_to_i16x16_neon_, nk_load_b256_neon_,
                     nk_partial_load_b16x16_neon_, nk_dot_update_e3m2x16_neonsdot, nk_dot_finalize_e3m2x16_neonsdot,
                     nk_store_b128_neon_, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_tile_(nk_dots_tile_symmetric_e3m2_neonsdot_, nk_e3m2_t, nk_e3m2_t, nk_f32_t, nk_b256_vec_t,
                     nk_dot_state_e3m2x16_neonsdot_t, nk_b128_vec_t, nk_dot_init_e3m2x16_neonsdot,
                     nk_load_e3m2x16_to_i16x16_neon_, nk_partial_load_e3m2x16_to_i16x16_neon_,
                     nk_load_e3m2x16_to_i16x16_neon_, nk_partial_load_e3m2x16_to_i16x16_neon_,
                     nk_dot_update_e3m2x16_neonsdot, nk_dot_finalize_e3m2x16_neonsdot, nk_store_b128_neon_,
                     /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_dots_packed_(nk_dots_packed_e3m2_neonsdot_, nk_dots_tile_e3m2_neonsdot_, nk_e3m2_t, nk_i16_t, nk_f32_t,
                       /*register_rows=*/4)
nk_define_dots_symmetric_(nk_dots_symmetric_e3m2_neonsdot_, nk_dots_tile_symmetric_e3m2_neonsdot_,
                          nk_dots_sums_none_serial_, nk_e3m2_t, nk_f32_t, /*dimensions_per_value=*/1,
                          /*register_rows=*/4)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_(nk_dots_pack_nvfp4_neonsdot_, nk_nvfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b512_vec_t,
                     nk_e2m1x64_to_i8x64_neon_, nk_partial_load_e2m1x64_to_i8x64_neon_, nk_store_b512_neon_,
                     nk_partial_store_i8x64_neon_, nk_dots_pack_scales_bytes_serial_, nk_dots_sumsq_e2m1_serial_,
                     /*simd_width=*/32, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_nvfp4_neonsdot_, nk_u16_t, nk_dot_operand_scaled_i8x64_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_nvfp4x64_neon_, nk_dot_update_scaled_nvfp4x64_neonsdot,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/64, /*register_rows=*/2,
                                  /*register_columns=*/4)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_nvfp4_neonsdot_, nk_u16_t, nk_dot_operand_scaled_i8x64_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_nvfp4x64_neon_, nk_dot_update_scaled_nvfp4x64_neonsdot,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/64)
nk_define_dots_packed_block_scaled_(nk_dots_packed_nvfp4_neonsdot_, nk_dots_pack_nvfp4_neonsdot_,
                                    nk_dots_tile_nvfp4_neonsdot_, nk_dots_sumsq_nvfp4_neonsdot_,
                                    nk_dots_recompute_nvfp4_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_nvfp4_k,
                                    nk_nvfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                    /*register_columns=*/4)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_nvfp4_neonsdot_, nk_dots_pack_nvfp4_neonsdot_,
                                       nk_dots_tile_nvfp4_neonsdot_, nk_dots_sumsq_nvfp4_neonsdot_,
                                       nk_dots_recompute_nvfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_nvfp4_k, nk_nvfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2, /*register_rows=*/2,
                                       /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_(nk_dots_pack_mxfp4_neonsdot_, nk_mxfp4_k, nk_e2m1x2_t, nk_u16_t, nk_f32_t, nk_b1024_vec_t,
                     nk_e2m1x128_to_i8x128_neon_, nk_partial_load_e2m1x128_to_i8x128_neon_, nk_store_i8x128_neon_,
                     nk_partial_store_i8x128_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m1_serial_, /*simd_width=*/64, /*dimensions_per_value=*/2)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp4_neonsdot_, nk_u16_t, nk_dot_operand_scaled_i8x128_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e2m1x128_neon_, nk_dot_update_scaled_i8x128_neonsdot,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/128, /*register_rows=*/4,
                                  /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp4_neonsdot_, nk_u16_t, nk_dot_operand_scaled_i8x128_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e2m1x128_neon_, nk_dot_update_scaled_i8x128_neonsdot,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp4_neonsdot_, nk_dots_pack_mxfp4_neonsdot_,
                                    nk_dots_tile_mxfp4_neonsdot_, nk_dots_sumsq_mxfp4_neonsdot_,
                                    nk_dots_recompute_mxfp4_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp4_k,
                                    nk_mxfp4_cref_t, nk_u16_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp4_neonsdot_, nk_dots_pack_mxfp4_neonsdot_,
                                       nk_dots_tile_mxfp4_neonsdot_, nk_dots_sumsq_mxfp4_neonsdot_,
                                       nk_dots_recompute_mxfp4_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp4_k, nk_mxfp4_cref_t, nk_u16_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*register_rows=*/4,
                                       /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_(nk_dots_pack_mxfp6e2m3_neonsdot_, nk_mxfp6e2m3_k, nk_e2m3_t, nk_i8_t, nk_f32_t, nk_b1024_vec_t,
                     nk_e2m3x128_to_i8x128_neon_, nk_partial_load_e2m3x128_to_i8x128_neon_, nk_store_i8x128_neon_,
                     nk_partial_store_i8x128_neon_, nk_dots_pack_scales_rebased_ue8m0_serial_,
                     nk_dots_sumsq_e2m3_neonsdot_, /*simd_width=*/128, /*dimensions_per_value=*/1)

nk_define_dots_tile_block_scaled_(nk_dots_tile_mxfp6e2m3_neonsdot_, nk_i8_t, nk_dot_operand_scaled_i8x128_neon_t,
                                  nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                  nk_load_scaled_e2m3x128_neon_, nk_dot_update_scaled_i8x128_neonsdot,
                                  nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/128, /*register_rows=*/4,
                                  /*register_columns=*/8)
nk_define_dots_sumsq_block_scaled_(nk_dots_sumsq_mxfp6e2m3_neonsdot_, nk_i8_t, nk_dot_operand_scaled_i8x128_neon_t,
                                   nk_dot_state_scaled_f32_neon_t, nk_dot_init_scaled_f32_neon,
                                   nk_load_scaled_e2m3x128_neon_, nk_dot_update_scaled_i8x128_neonsdot,
                                   nk_dot_finalize_scaled_f32_neon, /*depth_simd_dimensions=*/128)
nk_define_dots_packed_block_scaled_(nk_dots_packed_mxfp6e2m3_neonsdot_, nk_dots_pack_mxfp6e2m3_neonsdot_,
                                    nk_dots_tile_mxfp6e2m3_neonsdot_, nk_dots_sumsq_mxfp6e2m3_neonsdot_,
                                    nk_dots_recompute_mxfp6e2m3_neon_, nk_dots_scales_stage_neon_,
                                    nk_dot_f32x4_from_relative_neon_, nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k,
                                    nk_mxfp6e2m3_cref_t, nk_i8_t, /*normalized=*/0, /*prepare_norms=*/0,
                                    /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
nk_define_dots_symmetric_block_scaled_(nk_dots_symmetric_mxfp6e2m3_neonsdot_, nk_dots_pack_mxfp6e2m3_neonsdot_,
                                       nk_dots_tile_mxfp6e2m3_neonsdot_, nk_dots_sumsq_mxfp6e2m3_neonsdot_,
                                       nk_dots_recompute_mxfp6e2m3_serial_, nk_dots_scales_stage_neon_,
                                       nk_dots_scales_table_neon_, nk_dot_f32x4_from_relative_neon_,
                                       nk_dot_from_wide_f32_serial_, nk_mxfp6e2m3_k, nk_mxfp6e2m3_cref_t, nk_i8_t,
                                       /*normalized=*/0, /*prepare_norms=*/0,
                                       /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*register_rows=*/4,
                                       /*register_columns=*/8)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_NEONSDOT
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=16 (16 i8s = 16 bytes = NEON register width) */
nk_define_dots_pack_entries_(i8, neonsdot, nk_i8_t, nk_u32_t, nk_dots_pack_i8_neonsdot_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, i8, neonsdot, nk_i32_t, nk_dots_packed_i8_neonsdot_, nk_dots_symmetric_i8_neonsdot_)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=16 (16 u8s = 16 bytes = NEON register width) */
nk_define_dots_pack_entries_(u8, neonsdot, nk_u8_t, nk_u32_t, nk_dots_pack_u8_neonsdot_, /*depth_simd_dimensions=*/16,
                             /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u8, neonsdot, nk_u32_t, nk_dots_packed_u8_neonsdot_, nk_dots_symmetric_u8_neonsdot_)
#endif

#if NUMKONG_DTYPE_I4
/* I4 GEMM: depth_simd_dimensions=32 (32 nibbles = 16 bytes = NEON register width) */
nk_define_dots_pack_entries_(i4, neonsdot, nk_i4x2_t, nk_u32_t, nk_dots_pack_i4_neonsdot_, /*depth_simd_dimensions=*/32,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, i4, neonsdot, nk_i32_t, nk_dots_packed_i4_neonsdot_, nk_dots_symmetric_i4_neonsdot_)
#endif

#if NUMKONG_DTYPE_U4
/* U4 GEMM: depth_simd_dimensions=32 (32 nibbles = 16 bytes = NEON register width) */
nk_define_dots_pack_entries_(u4, neonsdot, nk_u4x2_t, nk_u32_t, nk_dots_pack_u4_neonsdot_, /*depth_simd_dimensions=*/32,
                             /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, u4, neonsdot, nk_u32_t, nk_dots_packed_u4_neonsdot_, nk_dots_symmetric_u4_neonsdot_)
#endif

/*  E2M3: B packs as the signed bytes eight times its values, so only A decodes in the loop */
#if NUMKONG_DTYPE_E2M3
nk_define_dots_pack_entries_(e2m3, neonsdot, nk_i8_t, nk_f32_t, nk_dots_pack_e2m3_neonsdot_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m3, neonsdot, nk_f32_t, nk_dots_packed_e2m3_neonsdot_, nk_dots_symmetric_e2m3_neonsdot_)
#endif

#if NUMKONG_DTYPE_E2M1
/* E2M1: depth_simd_dimensions=32 (16 bytes = 32 nibbles = NEON register width) */
nk_define_dots_pack_entries_(e2m1, neonsdot, nk_e2m1x2_t, nk_f32_t, nk_dots_pack_e2m1_neonsdot_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e2m1, neonsdot, nk_f32_t, nk_dots_packed_e2m1_neonsdot_, nk_dots_symmetric_e2m1_neonsdot_)
#endif

/*  E3M2: B packs as the halfwords sixteen times its values, so only A decodes in the loop */
#if NUMKONG_DTYPE_E3M2
nk_define_dots_pack_entries_(e3m2, neonsdot, nk_i16_t, nk_f32_t, nk_dots_pack_e3m2_neonsdot_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, e3m2, neonsdot, nk_f32_t, nk_dots_packed_e3m2_neonsdot_, nk_dots_symmetric_e3m2_neonsdot_)
#endif

/*  NVFP4, MXFP4 and MXFP6 E2M3 share the base NEON packs: 4 SDOT per 64-element NVFP4 step and 8
 *  per 128-element MX step, one SDOT lane per block */
#if NUMKONG_DTYPE_NVFP4
nk_define_dots_pack_entries_(nvfp4, neonsdot, nk_u16_t, nk_f32_t, nk_dots_pack_nvfp4_neonsdot_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, nvfp4, neonsdot, nk_f32_t, nk_dots_packed_nvfp4_neonsdot_,
                        nk_dots_symmetric_nvfp4_neonsdot_)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_dots_pack_entries_(mxfp4, neonsdot, nk_u16_t, nk_f32_t, nk_dots_pack_mxfp4_neonsdot_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp4, neonsdot, nk_f32_t, nk_dots_packed_mxfp4_neonsdot_,
                        nk_dots_symmetric_mxfp4_neonsdot_)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_dots_pack_entries_(mxfp6e2m3, neonsdot, nk_i8_t, nk_f32_t, nk_dots_pack_mxfp6e2m3_neonsdot_,
                             /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*sum_bytes=*/0)
nk_define_dots_entries_(dots, mxfp6e2m3, neonsdot, nk_f32_t, nk_dots_packed_mxfp6e2m3_neonsdot_,
                        nk_dots_symmetric_mxfp6e2m3_neonsdot_)
#endif
#endif // NUMKONG_FAMILY_DOTS

#endif // NUMKONG_TARGET_NEONSDOT

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONSDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_DOTS_NEONSDOT_H
