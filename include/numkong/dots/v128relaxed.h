/**
 *  @file include/numkong/dots/v128relaxed.h
 *  @author Ash Vardanian
 *  @date March 5, 2026
 *  @brief SIMD-accelerated Batched Dot Products for WASM Relaxed SIMD.
 *
 *  @sa c/numkong/dots.h
 *
 *  Uses relaxed SIMD dot products for integer GEMM. I8 uses 2 × relaxed_dot with bit-split,
 *  b_low + (-128) · b_high. U8 uses 2 × relaxed_dot with signed reinterpretation and b_sums
 *  compensation. E2M3 uses standard single-register state, no correction.
 */
#ifndef NUMKONG_DOTS_V128RELAXED_H
#define NUMKONG_DOTS_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/dot/v128relaxed.h"
#include "numkong/dots/v128.h" // `nk_dots_reduce_sumsq_i8_v128_`
#include "numkong/dots/serial.h"
#include "numkong/reduce/v128relaxed.h" // `nk_reduce_moments_contiguous_f32_v128relaxed_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

#pragma region Norms

NUMKONG_INLINE nk_f64_t nk_dots_reduce_sumsq_f64_v128relaxed_(nk_f64_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f64_v128_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f64_t nk_dots_reduce_sumsq_f32_v128relaxed_(nk_f32_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f64_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f32_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_f16_v128relaxed_(nk_f16_t const *data, nk_size_t count, nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_f16_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_bf16_v128relaxed_(nk_bf16_t const *data, nk_size_t count,
                                                               nk_size_t stride) {
    nk_f32_t sum_low, sum_high, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_bf16_v128_(data, count, &sum_low, &sum_high, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e4m3_v128relaxed_(nk_e4m3_t const *data, nk_size_t count,
                                                               nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e4m3_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e5m2_v128relaxed_(nk_e5m2_t const *data, nk_size_t count,
                                                               nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e5m2_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e2m3_v128relaxed_(nk_e2m3_t const *data, nk_size_t count,
                                                               nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e2m3_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

NUMKONG_INLINE nk_f32_t nk_dots_reduce_sumsq_e3m2_v128relaxed_(nk_e3m2_t const *data, nk_size_t count,
                                                               nk_size_t stride) {
    nk_f32_t sum, sumsq;
    nk_unused_(stride);
    nk_reduce_moments_contiguous_e3m2_v128relaxed_(data, count, &sum, &sumsq);
    return sumsq;
}

#pragma endregion Norms

#if NUMKONG_TARGET_V128RELAXED
/* I8 GEMM: depth_simd_dimensions=16 — standard (correction depends on both A and B) */
nk_define_cross_pack_size_(dots, i8, v128relaxed, i8, i8, /*norm_value_type=*/u32, /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, i8, v128relaxed)
nk_define_cross_pack_(dots, i8, v128relaxed, i8, i8, nk_b128_vec_t, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                      nk_store_b128_v128_, nk_partial_store_b8x16_serial_,
                      /*simd_width=*/16, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_i8_v128_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, i8, v128relaxed, i8, i32, nk_b128_vec_t, nk_dot_i8x16_state_v128relaxed_t,
                           nk_b128_vec_t, nk_dot_i8x16_init_v128relaxed, nk_load_b128_v128_,
                           nk_partial_load_b8x16_serial_, nk_dot_i8x16_update_v128relaxed,
                           nk_dot_i8x16_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, i8, v128relaxed, i8, i8, i32, nk_b128_vec_t, nk_dot_i8x16_state_v128relaxed_t,
                        nk_b128_vec_t, nk_dot_i8x16_init_v128relaxed, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                        nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_dot_i8x16_update_v128relaxed,
                        nk_dot_i8x16_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)

/*  U8 GEMM: depth_simd_dimensions = 16, compensated by 2 relaxed_dot calls with a bit split and a
 *  b_sums correction. */
nk_define_cross_packed_shape_(dots, u8, v128relaxed)
nk_define_cross_compensated_pack_size_(dots, u8, v128relaxed, u8, u8,
                                       /*sum_value_type=*/u32, /*norm_value_type=*/u32,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_compensated_pack_(dots, u8, v128relaxed, u8, u8, nk_b128_vec_t, nk_load_b128_v128_,
                                  nk_partial_load_b8x16_serial_, nk_store_b128_v128_, nk_partial_store_b8x16_serial_,
                                  /*simd_width=*/16, /*sum_value_type=*/u32,
                                  /*norm_value_type=*/u32, nk_dots_reduce_moments_u8_v128_,
                                  /*depth_simd_dimensions=*/16,
                                  /*dimensions_per_value=*/1)
nk_define_cross_compensated_symmetric_(dots, u8, v128relaxed, u8, u32,
                                       /*sum_value_type=*/u32, /*norm_value_type=*/u32, nk_b128_vec_t,
                                       nk_dot_u8x16_state_v128relaxed_t, nk_b128_vec_t, nk_dot_u8x16_init_v128relaxed,
                                       nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                                       nk_dot_u8x16_update_v128relaxed, nk_dot_u8x16_finalize_v128relaxed,
                                       nk_store_b128_v128_, nk_partial_store_b32x4_serial_, nk_load_b128_v128_,
                                       nk_partial_load_b32x4_serial_, nk_sum_u8x16_state_v128_t,
                                       nk_sum_u8x16_init_v128, //
                                       nk_sum_u8x16_update_v128, nk_sum_u8x16_finalize_v128,
                                       /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_compensated_packed_(dots, u8, v128relaxed, u8, u8, u32,
                                    /*sum_value_type=*/u32, /*norm_value_type=*/u32, nk_b128_vec_t,
                                    nk_dot_u8x16_state_v128relaxed_t, nk_b128_vec_t, nk_dot_u8x16_init_v128relaxed,
                                    nk_load_b128_v128_, nk_partial_load_b8x16_serial_, nk_load_b128_v128_,
                                    nk_partial_load_b8x16_serial_, nk_dot_u8x16_update_v128relaxed,
                                    nk_dot_u8x16_finalize_v128relaxed, nk_store_b128_v128_,
                                    nk_partial_store_b32x4_serial_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                    nk_dots_reduce_sum_stub_u8_serial_,
                                    /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)

/* E2M3 GEMM: depth_simd_dimensions=16 — standard (magnitudes fit u7, no correction) */
nk_define_cross_pack_size_(dots, e2m3, v128relaxed, e2m3, e2m3, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e2m3, v128relaxed)
nk_define_cross_pack_(dots, e2m3, v128relaxed, e2m3, e2m3, nk_b128_vec_t, nk_load_b128_v128_,
                      nk_partial_load_b8x16_serial_, nk_store_b128_v128_, nk_partial_store_b8x16_serial_,
                      /*simd_width=*/16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m3_v128relaxed_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e2m3, v128relaxed, e2m3, f32, nk_b128_vec_t, nk_dot_e2m3x16_state_v128relaxed_t,
                           nk_b128_vec_t, nk_dot_e2m3x16_init_v128relaxed, nk_load_b128_v128_,
                           nk_partial_load_b8x16_serial_, nk_dot_e2m3x16_update_v128relaxed,
                           nk_dot_e2m3x16_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e2m3, v128relaxed, e2m3, e2m3, f32, nk_b128_vec_t, nk_dot_e2m3x16_state_v128relaxed_t,
                        nk_b128_vec_t, nk_dot_e2m3x16_init_v128relaxed, nk_load_b128_v128_,
                        nk_partial_load_b8x16_serial_, nk_load_b128_v128_, nk_partial_load_b8x16_serial_,
                        nk_dot_e2m3x16_update_v128relaxed, nk_dot_e2m3x16_finalize_v128relaxed, nk_store_b128_v128_,
                        nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)

/*  E2M1 GEMM: depth_simd_dimensions = 32, as 32 nibbles span 16 bytes, with B magnitudes and signed
 *  A for relaxed_dot. */
nk_define_cross_pack_size_(dots, e2m1, v128relaxed, e2m1x2, e2m1x2, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/32,
                           /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e2m1, v128relaxed)
nk_define_cross_pack_(dots, e2m1, v128relaxed, e2m1x2, e2m1x2, nk_b128_vec_t, nk_load_b128_v128_,
                      nk_partial_load_b8x16_serial_, nk_store_b128_v128_, nk_partial_store_b8x16_serial_,
                      /*simd_width=*/16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e2m1_serial_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e2m1, v128relaxed, e2m1x2, f32, nk_b128_vec_t, nk_dot_e2m1x32_state_v128relaxed_t,
                           nk_b128_vec_t, nk_dot_e2m1x32_init_v128relaxed, nk_load_b128_v128_,
                           nk_partial_load_b4x32_serial_, nk_dot_e2m1x32_update_v128relaxed,
                           nk_dot_e2m1x32_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, e2m1, v128relaxed, e2m1x2, e2m1x2, f32, nk_b128_vec_t, nk_dot_e2m1x32_state_v128relaxed_t,
                        nk_b128_vec_t, nk_dot_e2m1x32_init_v128relaxed, nk_load_b128_v128_,
                        nk_partial_load_b4x32_serial_, nk_load_b128_v128_, nk_partial_load_b4x32_serial_,
                        nk_dot_e2m1x32_update_v128relaxed, nk_dot_e2m1x32_finalize_v128relaxed, nk_store_b128_v128_,
                        nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)

/* E3M2 GEMM: depth_simd_dimensions=16, B packed as exact signed halfwords times sixteen */
nk_define_cross_pack_size_(dots, e3m2, v128relaxed, e3m2, i16, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/16,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e3m2, v128relaxed)
nk_define_cross_pack_(dots, e3m2, v128relaxed, e3m2, i16, nk_b256_vec_t, nk_load_e3m2x16_to_i16x16_v128relaxed_,
                      nk_partial_load_e3m2x16_to_i16x16_v128relaxed_, nk_store_b256_v128_,
                      nk_partial_store_b16x16_serial_,
                      /*simd_width=*/16, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e3m2_v128relaxed_,
                      /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e3m2, v128relaxed, e3m2, f32, nk_b256_vec_t, nk_dot_e3m2x16_state_v128relaxed_t,
                           nk_b128_vec_t, nk_dot_e3m2x16_init_v128relaxed, nk_load_e3m2x16_to_i16x16_v128relaxed_,
                           nk_partial_load_e3m2x16_to_i16x16_v128relaxed_, nk_dot_e3m2x16_update_v128relaxed,
                           nk_dot_e3m2x16_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e3m2, v128relaxed, e3m2, i16, f32, nk_b256_vec_t, nk_dot_e3m2x16_state_v128relaxed_t,
                        nk_b128_vec_t, nk_dot_e3m2x16_init_v128relaxed, nk_load_e3m2x16_to_i16x16_v128relaxed_,
                        nk_partial_load_e3m2x16_to_i16x16_v128relaxed_, nk_load_b256_v128_,
                        nk_partial_load_b16x16_serial_, nk_dot_e3m2x16_update_v128relaxed,
                        nk_dot_e3m2x16_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/16, /*dimensions_per_value=*/1)

/* BF16 GEMM: depth_simd_dimensions=8, raw bf16 storage, shift+mask even/odd → f32 inline */
nk_define_cross_pack_size_(dots, bf16, v128relaxed, bf16, bf16, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/8,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, bf16, v128relaxed)
nk_define_cross_pack_(dots, bf16, v128relaxed, bf16, bf16, nk_b128_vec_t, nk_load_b128_v128_,
                      nk_partial_load_b16x8_serial_, nk_store_b128_v128_, nk_partial_store_b16x8_serial_,
                      /*simd_width=*/8, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_bf16_v128relaxed_,
                      /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, bf16, v128relaxed, bf16, f32, nk_b128_vec_t, nk_dot_bf16x8_state_v128relaxed_t,
                           nk_b128_vec_t, nk_dot_bf16x8_init_v128relaxed, nk_load_b128_v128_,
                           nk_partial_load_b16x8_serial_, nk_dot_bf16x8_update_v128relaxed,
                           nk_dot_bf16x8_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, bf16, v128relaxed, bf16, bf16, f32, nk_b128_vec_t, nk_dot_bf16x8_state_v128relaxed_t,
                        nk_b128_vec_t, nk_dot_bf16x8_init_v128relaxed, nk_load_b128_v128_,
                        nk_partial_load_b16x8_serial_, nk_load_b128_v128_, nk_partial_load_b16x8_serial_,
                        nk_dot_bf16x8_update_v128relaxed, nk_dot_bf16x8_finalize_v128relaxed, nk_store_b128_v128_,
                        nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/8, /*dimensions_per_value=*/1)

/* F16 GEMM: depth_simd_dimensions=4 — upcast to f32x4 via nk_f16x4_to_f32x4_v128relaxed_ */
nk_define_cross_pack_size_(dots, f16, v128relaxed, f16, f32, /*norm_value_type=*/f32, /*depth_simd_dimensions=*/4,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f16, v128relaxed)
nk_define_cross_pack_(dots, f16, v128relaxed, f16, f32, nk_b128_vec_t, nk_load_f16x4_to_f32x4_v128relaxed_,
                      nk_partial_load_f16x4_to_f32x4_v128relaxed_, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                      /*simd_width=*/4, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_f16_v128relaxed_,
                      /*depth_simd_dimensions=*/4,
                      /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_, /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f16, v128relaxed, f16, f32, nk_b128_vec_t, nk_dot_through_f32x4_state_v128relaxed_t_,
                           nk_b128_vec_t, nk_dot_through_f32x4_init_v128relaxed_, nk_load_f16x4_to_f32x4_v128relaxed_,
                           nk_partial_load_f16x4_to_f32x4_v128relaxed_, nk_dot_through_f32x4_update_v128relaxed_,
                           nk_dot_through_f32x4_finalize_v128relaxed_, nk_store_b128_v128_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f16, v128relaxed, f16, f32, f32, nk_b128_vec_t, nk_dot_through_f32x4_state_v128relaxed_t_,
                        nk_b128_vec_t, nk_dot_through_f32x4_init_v128relaxed_, nk_load_f16x4_to_f32x4_v128relaxed_,
                        nk_partial_load_f16x4_to_f32x4_v128relaxed_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                        nk_dot_through_f32x4_update_v128relaxed_, nk_dot_through_f32x4_finalize_v128relaxed_,
                        nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)

nk_define_cross_pack_size_(dots, f32, v128relaxed, f32, f32, /*norm_value_type=*/f64, /*depth_simd_dimensions=*/2,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f32, v128relaxed)
nk_define_cross_pack_(dots, f32, v128relaxed, f32, f32, nk_b128_vec_t, nk_load_b128_v128_,
                      nk_partial_load_b32x4_serial_, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                      /*simd_width=*/4, /*norm_value_type=*/f64, nk_dots_reduce_sumsq_f32_v128relaxed_,
                      /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f32, v128relaxed, f32, f64, nk_b64_vec_t, nk_dot_f32x2_state_v128relaxed_t,
                           nk_b256_vec_t, nk_dot_f32x2_init_v128relaxed, nk_load_b64_serial_,
                           nk_partial_load_b32x2_serial_, nk_dot_f32x2_update_v128relaxed,
                           nk_dot_f32x2_finalize_v128relaxed, nk_store_b256_v128_, nk_partial_store_b64x4_serial_,
                           /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f32, v128relaxed, f32, f32, f64, nk_b64_vec_t, nk_dot_f32x2_state_v128relaxed_t,
                        nk_b256_vec_t, nk_dot_f32x2_init_v128relaxed, nk_load_b64_serial_,
                        nk_partial_load_b32x2_serial_, nk_load_b64_serial_, nk_partial_load_b32x2_serial_,
                        nk_dot_f32x2_update_v128relaxed, nk_dot_f32x2_finalize_v128relaxed, nk_store_b256_v128_,
                        nk_partial_store_b64x4_serial_,
                        /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)

nk_define_cross_pack_size_(dots, f64, v128relaxed, f64, f64, /*norm_value_type=*/f64, /*depth_simd_dimensions=*/2,
                           /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, f64, v128relaxed)
nk_define_cross_pack_(dots, f64, v128relaxed, f64, f64, nk_b128_vec_t, nk_load_b128_v128_,
                      nk_partial_load_b64x2_serial_, nk_store_b128_v128_, nk_partial_store_b64x2_serial_,
                      /*simd_width=*/2, /*norm_value_type=*/f64, nk_dots_reduce_sumsq_f64_v128relaxed_,
                      /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, f64, v128relaxed, f64, f64, nk_b128_vec_t, nk_dot_f64x2_state_v128relaxed_t,
                           nk_b256_vec_t, nk_dot_f64x2_init_v128relaxed, nk_load_b128_v128_,
                           nk_partial_load_b64x2_serial_, nk_dot_f64x2_update_v128relaxed,
                           nk_dot_f64x2_finalize_v128relaxed, nk_store_b256_v128_, nk_partial_store_b64x4_serial_,
                           /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, f64, v128relaxed, f64, f64, f64, nk_b128_vec_t, nk_dot_f64x2_state_v128relaxed_t,
                        nk_b256_vec_t, nk_dot_f64x2_init_v128relaxed, nk_load_b128_v128_, nk_partial_load_b64x2_serial_,
                        nk_load_b128_v128_, nk_partial_load_b64x2_serial_, nk_dot_f64x2_update_v128relaxed,
                        nk_dot_f64x2_finalize_v128relaxed, nk_store_b256_v128_, nk_partial_store_b64x4_serial_,
                        /*depth_simd_dimensions=*/2, /*dimensions_per_value=*/1)

/* E4M3 GEMM: depth_simd_dimensions=4 — upcast to f32x4 via nk_e4m3x4_to_f32x4_v128relaxed_ */
nk_define_cross_pack_size_(dots, e4m3, v128relaxed, e4m3, f32, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e4m3, v128relaxed)
nk_define_cross_pack_(dots, e4m3, v128relaxed, e4m3, f32, nk_b128_vec_t, nk_load_e4m3x4_to_f32x4_v128relaxed_,
                      nk_partial_load_e4m3x4_to_f32x4_v128relaxed_, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                      /*simd_width=*/4, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e4m3_v128relaxed_,
                      /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e4m3, v128relaxed, e4m3, f32, nk_b128_vec_t, nk_dot_e4m3x4_state_v128relaxed_t,
                           nk_b128_vec_t, nk_dot_through_f32x4_init_v128relaxed_, nk_load_e4m3x4_to_f32x4_v128relaxed_,
                           nk_partial_load_e4m3x4_to_f32x4_v128relaxed_, nk_dot_through_f32x4_update_v128relaxed_,
                           nk_dot_through_f32x4_finalize_v128relaxed_, nk_store_b128_v128_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e4m3, v128relaxed, e4m3, f32, f32, nk_b128_vec_t, nk_dot_e4m3x4_state_v128relaxed_t,
                        nk_b128_vec_t, nk_dot_through_f32x4_init_v128relaxed_, nk_load_e4m3x4_to_f32x4_v128relaxed_,
                        nk_partial_load_e4m3x4_to_f32x4_v128relaxed_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                        nk_dot_through_f32x4_update_v128relaxed_, nk_dot_through_f32x4_finalize_v128relaxed_,
                        nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)

/* E5M2 GEMM: depth_simd_dimensions=4 — upcast to f32x4 via nk_e5m2x4_to_f32x4_v128_ */
nk_define_cross_pack_size_(dots, e5m2, v128relaxed, e5m2, f32, /*norm_value_type=*/f32,
                           /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, e5m2, v128relaxed)
nk_define_cross_pack_(dots, e5m2, v128relaxed, e5m2, f32, nk_b128_vec_t, nk_load_e5m2x4_to_f32x4_v128_,
                      nk_partial_load_e5m2x4_to_f32x4_v128_, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                      /*simd_width=*/4, /*norm_value_type=*/f32, nk_dots_reduce_sumsq_e5m2_v128relaxed_,
                      /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, e5m2, v128relaxed, e5m2, f32, nk_b128_vec_t, nk_dot_e5m2x4_state_v128relaxed_t,
                           nk_b128_vec_t, nk_dot_through_f32x4_init_v128relaxed_, nk_load_e5m2x4_to_f32x4_v128_,
                           nk_partial_load_e5m2x4_to_f32x4_v128_, nk_dot_through_f32x4_update_v128relaxed_,
                           nk_dot_through_f32x4_finalize_v128relaxed_, nk_store_b128_v128_,
                           nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)
nk_define_cross_packed_(dots, e5m2, v128relaxed, e5m2, f32, f32, nk_b128_vec_t, nk_dot_e5m2x4_state_v128relaxed_t,
                        nk_b128_vec_t, nk_dot_through_f32x4_init_v128relaxed_, nk_load_e5m2x4_to_f32x4_v128_,
                        nk_partial_load_e5m2x4_to_f32x4_v128_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                        nk_dot_through_f32x4_update_v128relaxed_, nk_dot_through_f32x4_finalize_v128relaxed_,
                        nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/4, /*dimensions_per_value=*/1)

/* U4 GEMM: depth_simd_dimensions=32 — nibble extraction + relaxed_dot */
nk_define_cross_pack_size_(dots, u4, v128relaxed, u4x2, u4x2, /*norm_value_type=*/u32,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, /*scale_bytes=*/1)
nk_define_cross_packed_shape_(dots, u4, v128relaxed)
nk_define_cross_pack_(dots, u4, v128relaxed, u4x2, u4x2, nk_b128_vec_t, nk_load_b128_v128_,
                      nk_partial_load_b8x16_serial_, nk_store_b128_v128_, nk_partial_store_b8x16_serial_,
                      /*simd_width=*/16, /*norm_value_type=*/u32, nk_dots_reduce_sumsq_u4_serial_,
                      /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2, nk_cross_pack_scales_bytes_serial_,
                      /*scale_bytes=*/1)
nk_define_cross_symmetric_(dots, u4, v128relaxed, u4x2, u32, nk_b128_vec_t, nk_dot_u4x32_state_v128relaxed_t,
                           nk_b128_vec_t, nk_dot_u4x32_init_v128relaxed, nk_load_b128_v128_,
                           nk_partial_load_b4x32_serial_, nk_dot_u4x32_update_v128relaxed,
                           nk_dot_u4x32_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                           /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_packed_(dots, u4, v128relaxed, u4x2, u4x2, u32, nk_b128_vec_t, nk_dot_u4x32_state_v128relaxed_t,
                        nk_b128_vec_t, nk_dot_u4x32_init_v128relaxed, nk_load_b128_v128_, nk_partial_load_b4x32_serial_,
                        nk_load_b128_v128_, nk_partial_load_b4x32_serial_, nk_dot_u4x32_update_v128relaxed,
                        nk_dot_u4x32_finalize_v128relaxed, nk_store_b128_v128_, nk_partial_store_b32x4_serial_,
                        /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)

/* I4 GEMM: depth_simd_dimensions=32, compensated (B sums precomputed in pack) */
nk_define_cross_packed_shape_(dots, i4, v128relaxed)
nk_define_cross_compensated_pack_size_(dots, i4, v128relaxed, i4x2, i4x2,
                                       /*sum_value_type=*/i32, /*norm_value_type=*/u32,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_compensated_pack_(dots, i4, v128relaxed, i4x2, i4x2, nk_b128_vec_t, nk_load_b128_v128_,
                                  nk_partial_load_b8x16_serial_, nk_store_b128_v128_, nk_partial_store_b8x16_serial_,
                                  /*simd_width=*/16, /*sum_value_type=*/i32,
                                  /*norm_value_type=*/u32, nk_dots_reduce_moments_i4_serial_,
                                  /*depth_simd_dimensions=*/32,
                                  /*dimensions_per_value=*/2)
nk_define_cross_compensated_symmetric_(dots, i4, v128relaxed, i4x2, i32,
                                       /*sum_value_type=*/i32, /*norm_value_type=*/u32, nk_b128_vec_t,
                                       nk_dot_i4x32_state_v128relaxed_t, nk_b128_vec_t, nk_dot_i4x32_init_v128relaxed,
                                       nk_load_b128_v128_, nk_partial_load_b4x32_serial_,
                                       nk_dot_i4x32_update_v128relaxed, nk_dot_i4x32_finalize_v128relaxed,
                                       nk_store_b128_v128_, nk_partial_store_b32x4_serial_, nk_load_b128_v128_,
                                       nk_partial_load_b32x4_serial_, nk_sum_i4x32_state_v128_t,
                                       nk_sum_i4x32_init_v128, //
                                       nk_sum_i4x32_update_v128, nk_sum_i4x32_finalize_v128,
                                       /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)
nk_define_cross_compensated_packed_(dots, i4, v128relaxed, i4x2, i4x2, i32,
                                    /*sum_value_type=*/i32, /*norm_value_type=*/u32, nk_b128_vec_t,
                                    nk_dot_i4x32_state_v128relaxed_t, nk_b128_vec_t, nk_dot_i4x32_init_v128relaxed,
                                    nk_load_b128_v128_, nk_partial_load_b4x32_serial_, nk_load_b128_v128_,
                                    nk_partial_load_b4x32_serial_, nk_dot_i4x32_update_v128relaxed,
                                    nk_dot_i4x32_finalize_v128relaxed, nk_store_b128_v128_,
                                    nk_partial_store_b32x4_serial_, nk_load_b128_v128_, nk_partial_load_b32x4_serial_,
                                    nk_dots_reduce_sum_stub_i4_serial_,
                                    /*depth_simd_dimensions=*/32, /*dimensions_per_value=*/2)

#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_DOTS_V128RELAXED_H
