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

#include "numkong/dots/serial.h" // `nk_cross_pack_scales_bytes_serial_`, `nk_define_cross_pack_size_`
#include "numkong/dots/neon.h" // `nk_cross_scaled_exact_wide_nvfp4_neon_`
#include "numkong/cast/neon.h" // `nk_load_b128_neon_`, `nk_store_b128_neon_`
#include "numkong/dot/neonsdot.h"    // `nk_dot_i8x16_state_neonsdot_t`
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

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_i8_neonsdot_(nk_i8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_reduce_moments_chunked_i8_neonsdot_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_u8_neonsdot_(nk_u8_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_reduce_moments_chunked_u8_neonsdot_(data, count, stride, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_i4_neonsdot_(nk_i4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_i64_t sum;
    nk_u64_t sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_i4_neonsdot_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_u32_t nk_dots_reduce_sumsq_u4_neonsdot_(nk_u4x2_t const *data, nk_size_t count, nk_size_t stride) {
    nk_u64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_u4_neonsdot_(data, count, &sum, &sumsq);
    return (nk_u32_t)sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e2m3_neonsdot_(nk_e2m3_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_reduce_moments_chunked_e2m3_neonsdot_(data, count, stride, &sum, &sumsq);
    return sumsq;
}

#pragma endregion Norms

#pragma region Packed Tiles

#if NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS
#if NUMKONG_DTYPE_I8
nk_define_cross_pack_rows_(dots, i8, neonsdot, i8, i8, nk_b128_vec_t, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                           nk_store_b128_neon_, nk_partial_store_b8x16_neon_, /*simd_width=*/16,
                           /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, i8, neonsdot, i8, i8, i32, nk_b128_vec_t, nk_dot_i8x16_state_neonsdot_t,
                             nk_b128_vec_t, nk_dot_i8x16_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                             nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_dot_i8x16_update_neonsdot,
                             nk_dot_i8x16_finalize_neonsdot, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U8
nk_define_cross_pack_rows_(dots, u8, neonsdot, u8, u8, nk_b128_vec_t, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                           nk_store_b128_neon_, nk_partial_store_b8x16_neon_, /*simd_width=*/16,
                           /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, u8, neonsdot, u8, u8, u32, nk_b128_vec_t, nk_dot_u8x16_state_neonsdot_t,
                             nk_b128_vec_t, nk_dot_u8x16_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                             nk_load_b128_neon_, nk_partial_load_b8x16_neon_, nk_dot_u8x16_update_neonsdot,
                             nk_dot_u8x16_finalize_neonsdot, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_I4
nk_define_cross_pack_rows_(dots, i4, neonsdot, i4x2, i4x2, nk_b128_vec_t, nk_load_b128_neon_,
                           nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, i4, neonsdot, i4x2, i4x2, i32, nk_b128_vec_t, nk_dot_i4x32_state_neonsdot_t,
                             nk_b128_vec_t, nk_dot_i4x32_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                             nk_load_b128_neon_, nk_partial_load_b4x32_neon_, nk_dot_i4x32_update_neonsdot,
                             nk_dot_i4x32_finalize_neonsdot, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_U4
nk_define_cross_pack_rows_(dots, u4, neonsdot, u4x2, u4x2, nk_b128_vec_t, nk_load_b128_neon_,
                           nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, u4, neonsdot, u4x2, u4x2, u32, nk_b128_vec_t, nk_dot_u4x32_state_neonsdot_t,
                             nk_b128_vec_t, nk_dot_u4x32_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                             nk_load_b128_neon_, nk_partial_load_b4x32_neon_, nk_dot_u4x32_update_neonsdot,
                             nk_dot_u4x32_finalize_neonsdot, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_rows_(dots, e2m3, neonsdot, e2m3, i8, nk_b128_vec_t, nk_load_e2m3x16_to_i8x16_neonsdot_,
                           nk_partial_load_e2m3x16_to_i8x16_neonsdot_, nk_store_b128_neon_,
                           nk_partial_store_b8x16_neon_, /*simd_width=*/16, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e2m3, neonsdot, e2m3, i8, f32, nk_b128_vec_t, nk_dot_e2m3x16_state_neonsdot_t,
                             nk_b128_vec_t, nk_dot_e2m3x16_init_neonsdot, nk_load_e2m3x16_to_i8x16_neonsdot_,
                             nk_partial_load_e2m3x16_to_i8x16_neonsdot_, nk_load_b128_neon_,
                             nk_partial_load_b8x16_neon_, nk_dot_e2m3x16_update_neonsdot,
                             nk_dot_e2m3x16_finalize_neonsdot, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E2M1
nk_define_cross_pack_rows_(dots, e2m1, neonsdot, e2m1x2, e2m1x2, nk_b128_vec_t, nk_load_b128_neon_,
                           nk_partial_load_b8x16_neon_, nk_store_b128_neon_, nk_partial_store_b8x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e2m1, neonsdot, e2m1x2, e2m1x2, f32, nk_b128_vec_t, nk_dot_e2m1x32_state_neonsdot_t,
                             nk_b128_vec_t, nk_dot_e2m1x32_init_neonsdot, nk_load_b128_neon_,
                             nk_partial_load_b4x32_neon_, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                             nk_dot_e2m1x32_update_neonsdot, nk_dot_e2m1x32_finalize_neonsdot, nk_store_b128_neon_,
                             nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_rows_(dots, e3m2, neonsdot, e3m2, i16, nk_b256_vec_t, nk_load_e3m2x16_to_i16x16_neon_,
                           nk_partial_load_e3m2x16_to_i16x16_neon_, nk_store_b256_neon_, nk_partial_store_b16x16_neon_,
                           /*simd_width=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_packed_tile_(dots, e3m2, neonsdot, e3m2, i16, f32, nk_b256_vec_t, nk_dot_e3m2x16_state_neonsdot_t,
                             nk_b128_vec_t, nk_dot_e3m2x16_init_neonsdot, nk_load_e3m2x16_to_i16x16_neon_,
                             nk_partial_load_e3m2x16_to_i16x16_neon_, nk_load_b256_neon_, nk_partial_load_b16x16_neon_,
                             nk_dot_e3m2x16_update_neonsdot, nk_dot_e3m2x16_finalize_neonsdot, nk_store_b128_neon_,
                             nk_partial_store_b32x4_neon_,
                             /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_rows_(dots, nvfp4, neonsdot, e2m1x2, u16, nk_b512_vec_t, nk_e2m1x64_to_i8x64_neon_,
                           nk_partial_load_e2m1x64_to_i8x64_neon_, nk_store_b512_neon_, nk_partial_store_i8x64_neon_,
                           /*simd_width=*/32, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_)

nk_define_cross_scaled_packed_tile_(dots, nvfp4, neonsdot, u16, nk_dot_scaled_i8x64_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_nvfp4x64_neon_, nk_dot_scaled_nvfp4x64_update_neonsdot,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_nvfp4_neon_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_, /*normalized=*/0,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2,
                                    /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_rows_(dots, mxfp4, neonsdot, e2m1x2, u16, nk_b1024_vec_t, nk_e2m1x128_to_i8x128_neon_,
                           nk_partial_load_e2m1x128_to_i8x128_neon_, nk_store_i8x128_neon_,
                           nk_partial_store_i8x128_neon_, /*simd_width=*/64, /*dimensions_per_value=*/2,
                           nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp4, neonsdot, u16, nk_dot_scaled_i8x128_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e2m1x128_neon_, nk_dot_scaled_i8x128_update_neonsdot,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp4_neon_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_, /*normalized=*/0,
                                    /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                    /*scale_bytes=*/1, /*register_rows=*/4, /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_rows_(dots, mxfp6e2m3, neonsdot, e2m3, i8, nk_b1024_vec_t, nk_e2m3x128_to_i8x128_neon_,
                           nk_partial_load_e2m3x128_to_i8x128_neon_, nk_store_i8x128_neon_,
                           nk_partial_store_i8x128_neon_, /*simd_width=*/128, /*dimensions_per_value=*/1,
                           nk_cross_pack_scales_ue8m0_rebased_serial_)

nk_define_cross_scaled_packed_tile_(dots, mxfp6e2m3, neonsdot, i8, nk_dot_scaled_i8x128_operand_neon_t,
                                    nk_dot_scaled_f32_state_neon_t, nk_dot_scaled_f32_init_neon,
                                    nk_load_scaled_e2m3x128_neon_, nk_dot_scaled_i8x128_update_neonsdot,
                                    nk_dot_scaled_f32_finalize_neon, nk_dot_f32x4_from_relative_neon_,
                                    nk_cross_scaled_exact_wide_mxfp6e2m3_neon_, nk_dot_from_wide_f32_serial_,
                                    nk_cross_scales_to_f32_neon_,
                                    /*normalized=*/0, /*prepare_norms=*/0, /*depth_simd_dimensions=*/128,
                                    /*dimensions_per_value=*/1, /*scale_bytes=*/1, /*register_rows=*/4,
                                    /*register_columns=*/8)
#endif
#endif // NUMKONG_FAMILY_DOTS || NUMKONG_FAMILY_SPATIALS

#pragma endregion Packed Tiles

#if NUMKONG_TARGET_NEONSDOT
#if NUMKONG_FAMILY_DOTS
#if NUMKONG_DTYPE_I8
/* I8 GEMM: depth_simd_dimensions=16 (16 i8s = 16 bytes = NEON register width) */
nk_define_cross_pack_size_(dots, i8, neonsdot, i8, i8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, i8, neonsdot)
nk_define_cross_pack_(dots, i8, neonsdot, i8, i8, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_i8_neonsdot_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, i8, neonsdot, i8, i32, nk_b128_vec_t, nk_dot_i8x16_state_neonsdot_t, nk_b128_vec_t,
                           nk_dot_i8x16_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                           nk_dot_i8x16_update_neonsdot, nk_dot_i8x16_finalize_neonsdot, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, i8, neonsdot, i8, i32, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_U8
/* U8 GEMM: depth_simd_dimensions=16 (16 u8s = 16 bytes = NEON register width) */
nk_define_cross_pack_size_(dots, u8, neonsdot, u8, u8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u8, neonsdot)
nk_define_cross_pack_(dots, u8, neonsdot, u8, u8, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_u8_neonsdot_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u8, neonsdot, u8, u32, nk_b128_vec_t, nk_dot_u8x16_state_neonsdot_t, nk_b128_vec_t,
                           nk_dot_u8x16_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b8x16_neon_,
                           nk_dot_u8x16_update_neonsdot, nk_dot_u8x16_finalize_neonsdot, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, u8, neonsdot, u8, u32, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_I4
/* I4 GEMM: depth_simd_dimensions=32 (32 nibbles = 16 bytes = NEON register width) */
nk_define_cross_pack_size_(dots, i4, neonsdot, i4x2, i4x2, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, i4, neonsdot)
nk_define_cross_pack_(dots, i4, neonsdot, i4x2, i4x2, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_i4_neonsdot_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, i4, neonsdot, i4x2, i32, nk_b128_vec_t, nk_dot_i4x32_state_neonsdot_t, nk_b128_vec_t,
                           nk_dot_i4x32_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                           nk_dot_i4x32_update_neonsdot, nk_dot_i4x32_finalize_neonsdot, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, i4, neonsdot, i4x2, i32, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

#if NUMKONG_DTYPE_U4
/* U4 GEMM: depth_simd_dimensions=32 (32 nibbles = 16 bytes = NEON register width) */
nk_define_cross_pack_size_(dots, u4, neonsdot, u4x2, u4x2, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u4, neonsdot)
nk_define_cross_pack_(dots, u4, neonsdot, u4x2, u4x2, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_u4_neonsdot_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u4, neonsdot, u4x2, u32, nk_b128_vec_t, nk_dot_u4x32_state_neonsdot_t, nk_b128_vec_t,
                           nk_dot_u4x32_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                           nk_dot_u4x32_update_neonsdot, nk_dot_u4x32_finalize_neonsdot, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, u4, neonsdot, u4x2, u32, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

/*  E2M3: B packs as the signed bytes eight times its values, so only A decodes in the loop */
#if NUMKONG_DTYPE_E2M3
nk_define_cross_pack_size_(dots, e2m3, neonsdot, e2m3, i8, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e2m3, neonsdot)
nk_define_cross_pack_(dots, e2m3, neonsdot, e2m3, i8, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m3_neonsdot_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e2m3, neonsdot, e2m3, f32, nk_b128_vec_t, nk_dot_e2m3x16_state_neonsdot_t,
                           nk_b128_vec_t, nk_dot_e2m3x16_init_neonsdot, nk_load_e2m3x16_to_i8x16_neonsdot_,
                           nk_partial_load_e2m3x16_to_i8x16_neonsdot_, nk_dot_e2m3x16_update_neonsdot,
                           nk_dot_e2m3x16_finalize_neonsdot, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e2m3, neonsdot, e2m3, f32, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

#if NUMKONG_DTYPE_E2M1
/* E2M1: depth_simd_dimensions=32 (16 bytes = 32 nibbles = NEON register width) */
nk_define_cross_pack_size_(dots, e2m1, neonsdot, e2m1x2, e2m1x2, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e2m1, neonsdot)
nk_define_cross_pack_(dots, e2m1, neonsdot, e2m1x2, e2m1x2, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m1_serial_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e2m1, neonsdot, e2m1x2, f32, nk_b128_vec_t, nk_dot_e2m1x32_state_neonsdot_t,
                           nk_b128_vec_t, nk_dot_e2m1x32_init_neonsdot, nk_load_b128_neon_, nk_partial_load_b4x32_neon_,
                           nk_dot_e2m1x32_update_neonsdot, nk_dot_e2m1x32_finalize_neonsdot, nk_store_b128_neon_,
                           nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, e2m1, neonsdot, e2m1x2, f32, /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
#endif

/*  E3M2: B packs as the halfwords sixteen times its values, so only A decodes in the loop */
#if NUMKONG_DTYPE_E3M2
nk_define_cross_pack_size_(dots, e3m2, neonsdot, e3m2, i16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e3m2, neonsdot)
nk_define_cross_pack_(dots, e3m2, neonsdot, e3m2, i16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e3m2_neon_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e3m2, neonsdot, e3m2, f32, nk_b256_vec_t, nk_dot_e3m2x16_state_neonsdot_t,
                           nk_b128_vec_t, nk_dot_e3m2x16_init_neonsdot, nk_load_e3m2x16_to_i16x16_neon_,
                           nk_partial_load_e3m2x16_to_i16x16_neon_, nk_dot_e3m2x16_update_neonsdot,
                           nk_dot_e3m2x16_finalize_neonsdot, nk_store_b128_neon_, nk_partial_store_b32x4_neon_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e3m2, neonsdot, e3m2, f32, /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
#endif

/*  NVFP4, MXFP4 and MXFP6 E2M3 share the base NEON packs: 4 SDOT per 64-element NVFP4 step and 8
 *  per 128-element MX step, one SDOT lane per block */
#if NUMKONG_DTYPE_NVFP4
nk_define_cross_pack_size_(dots, nvfp4, neonsdot, e2m1x2, u16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/128,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, nvfp4, neonsdot)
nk_define_cross_pack_(dots, nvfp4, neonsdot, e2m1x2, u16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m1_serial_,
                      /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, nvfp4, neonsdot, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, nvfp4, neonsdot, u16, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/64, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/2, /*register_columns=*/4)
#endif

#if NUMKONG_DTYPE_MXFP4
nk_define_cross_pack_size_(dots, mxfp4, neonsdot, e2m1x2, u16, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/128,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp4, neonsdot)
nk_define_cross_pack_(dots, mxfp4, neonsdot, e2m1x2, u16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m1_serial_,
                      /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp4, neonsdot, u16, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp4, neonsdot, u16, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/2,
                                  /*scale_bytes=*/1, /*register_rows=*/4, /*register_columns=*/8)
#endif

#if NUMKONG_DTYPE_MXFP6E2M3
nk_define_cross_pack_size_(dots, mxfp6e2m3, neonsdot, e2m3, i8, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/128,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, mxfp6e2m3, neonsdot)
nk_define_cross_pack_(dots, mxfp6e2m3, neonsdot, e2m3, i8, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m3_neonsdot_,
                      /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_scaled_packed_(dots, mxfp6e2m3, neonsdot, i8, /*scale_bytes=*/1)
nk_define_cross_scaled_symmetric_(dots, mxfp6e2m3, neonsdot, i8, nk_dot_from_wide_f32_serial_, /*normalized=*/0,
                                  /*prepare_norms=*/0, /*depth_simd_dimensions=*/128, /*dimensions_per_value=*/1,
                                  /*scale_bytes=*/1, /*register_rows=*/4, /*register_columns=*/8)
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
