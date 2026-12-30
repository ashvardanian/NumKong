/**
 *  @file include/numkong/spatial/v128relaxed.h
 *  @author Ash Vardanian
 *  @date February 2, 2026
 *  @brief SIMD-accelerated spatial similarity measures for WASM.
 *
 *  Contains:
 *  - Euclidean (L2) distance
 *  - Squared Euclidean (L2SQ) distance
 *  - Angular distance (1 - cosine similarity)
 *
 *  For dtypes:
 *  - 64-bit IEEE floating point (f64)
 *  - 32-bit IEEE floating point (f32)
 *  - 16-bit IEEE floating point (f16)
 *  - 16-bit brain floating point (bf16)
 *  - 8-bit mini-floats (e4m3, e5m2, e2m3, e3m2)
 *  - 8-bit signed and unsigned integers (i8, u8)
 *
 *  Key improvements:
 *  - F32 → F64 upcast for angular_f32 (matches Haswell/NEON precision strategy)
 *  - Parallel SIMD sqrt for normalization (computes both sqrts simultaneously)
 *  - Edge case handling (zero vectors, numerical stability)
 *  - Uses relaxed FMA for optimal throughput
 *  - Integer distances ride one @c relaxed_dot sign-split pass for the dot and both norms
 *
 *  @sa include/numkong/spatial/v128.h for the SIMD128 twins of the bf16, i8 and u8 kernels.
 *  @sa include/numkong/spatial/haswell.h for the matching x86 pattern.
 *  @sa include/numkong/spatial/neon.h for the matching ARM pattern.
 */

#ifndef NUMKONG_SPATIAL_V128RELAXED_H
#define NUMKONG_SPATIAL_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/types.h"            // `nk_f32_t`
#include "numkong/spatial/v128.h"     // `nk_angular_normalize_f64_v128_`, `nk_angular_normalize_f32_v128_`
#include "numkong/reduce/v128.h"      // `nk_reduce_add_f32x4_v128_`, `nk_reduce_add_i32x4_v128_`
#include "numkong/dot/v128.h"         // `nk_dot2_f64x2_v128_`, `nk_dot_stable_sum_f64x2_v128_`
#include "numkong/cast/serial.h"      // `nk_load_b32_serial_`
#include "numkong/cast/v128.h"        // `nk_load_b128_v128_`, `nk_e5m2x4_to_f32x4_v128_`
#include "numkong/cast/v128relaxed.h" // `nk_f16x4_to_f32x4_v128relaxed_`
#include "numkong/dot/v128relaxed.h"  // `nk_dot_update_nvfp4x128_v128relaxed`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

#pragma region F32 and F64 Floats

NUMKONG_INLINE void nk_squared_distance_f32_v128relaxed_(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                         nk_f64_t *result) {
    v128_t sum_f64x2 = wasm_f64x2_splat(0.0);
    nk_f32_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b64_vec_t a_f32_vec, b_f32_vec;

nk_sqeuclidean_f32_v128relaxed_cycle:
    if (count_scalars < 2) {
        nk_partial_load_b32x2_serial_(a_scalars, &a_f32_vec, count_scalars);
        nk_partial_load_b32x2_serial_(b_scalars, &b_f32_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b64_serial_(a_scalars, &a_f32_vec);
        nk_load_b64_serial_(b_scalars, &b_f32_vec);
        a_scalars += 2, b_scalars += 2, count_scalars -= 2;
    }
    v128_t a_f32x2 = wasm_i64x2_splat(a_f32_vec.u64);
    v128_t b_f32x2 = wasm_i64x2_splat(b_f32_vec.u64);
    v128_t a_f64x2 = wasm_f64x2_promote_low_f32x4(a_f32x2);
    v128_t b_f64x2 = wasm_f64x2_promote_low_f32x4(b_f32x2);
    v128_t diff_f64x2 = wasm_f64x2_sub(a_f64x2, b_f64x2);
    sum_f64x2 = wasm_f64x2_relaxed_madd(diff_f64x2, diff_f64x2, sum_f64x2);
    if (count_scalars) goto nk_sqeuclidean_f32_v128relaxed_cycle;

    *result = nk_reduce_add_f64x2_v128_(sum_f64x2);
}

NUMKONG_INLINE void nk_squared_distance_f64_v128relaxed_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                         nk_f64_t *result) {
    v128_t sum_f64x2 = wasm_f64x2_splat(0.0), compensation_f64x2 = wasm_f64x2_splat(0.0);
    nk_f64_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b128_vec_t a_vec, b_vec;

nk_sqeuclidean_f64_v128relaxed_cycle:
    if (count_scalars < 2) {
        nk_partial_load_b64x2_serial_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b64x2_serial_(b_scalars, &b_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b128_v128_(a_scalars, &a_vec);
        nk_load_b128_v128_(b_scalars, &b_vec);
        a_scalars += 2, b_scalars += 2, count_scalars -= 2;
    }
    v128_t diff_f64x2 = wasm_f64x2_sub(a_vec.v128, b_vec.v128);
    nk_dot2_f64x2_v128_(&sum_f64x2, &compensation_f64x2, diff_f64x2, diff_f64x2);
    if (count_scalars) goto nk_sqeuclidean_f64_v128relaxed_cycle;

    *result = nk_dot_stable_sum_f64x2_v128_(sum_f64x2, compensation_f64x2);
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

NUMKONG_INLINE void nk_squared_distance_f16_v128relaxed_(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                         nk_f32_t *result) {
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);
    nk_f16_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b64_vec_t a_f16_vec, b_f16_vec;

nk_sqeuclidean_f16_v128relaxed_cycle:
    // Tail or full load
    if (count_scalars < 4) {
        nk_partial_load_b16x4_serial_(a_scalars, &a_f16_vec, count_scalars);
        nk_partial_load_b16x4_serial_(b_scalars, &b_f16_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b64_serial_(a_scalars, &a_f16_vec);
        nk_load_b64_serial_(b_scalars, &b_f16_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }

    // Convert f16 → f32 (4 elements)
    nk_b128_vec_t a_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(a_f16_vec);
    nk_b128_vec_t b_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(b_f16_vec);

    // Accumulate (a - b)²
    v128_t diff_f32x4 = wasm_f32x4_sub(a_f32_vec.v128, b_f32_vec.v128);
    sum_f32x4 = wasm_f32x4_relaxed_madd(diff_f32x4, diff_f32x4, sum_f32x4);

    if (count_scalars) goto nk_sqeuclidean_f16_v128relaxed_cycle;

    *result = nk_reduce_add_f32x4_v128_(sum_f32x4);
}

NUMKONG_INLINE void nk_squared_distance_bf16_v128relaxed_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                          nk_f32_t *result) {
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t mask_high_u32x4 = wasm_i32x4_splat((int)0xFFFF0000);
    nk_bf16_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b128_vec_t a_bf16_vec, b_bf16_vec;

nk_sqeuclidean_bf16_v128relaxed_cycle:
    if (count_scalars < 8) {
        nk_partial_load_b16x8_serial_(a_scalars, &a_bf16_vec, count_scalars);
        nk_partial_load_b16x8_serial_(b_scalars, &b_bf16_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b128_v128_(a_scalars, &a_bf16_vec);
        nk_load_b128_v128_(b_scalars, &b_bf16_vec);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    v128_t a_even_f32x4 = wasm_i32x4_shl(a_bf16_vec.v128, 16);
    v128_t b_even_f32x4 = wasm_i32x4_shl(b_bf16_vec.v128, 16);
    v128_t diff_even_f32x4 = wasm_f32x4_sub(a_even_f32x4, b_even_f32x4);
    sum_f32x4 = wasm_f32x4_relaxed_madd(diff_even_f32x4, diff_even_f32x4, sum_f32x4);
    v128_t a_odd_f32x4 = wasm_v128_and(a_bf16_vec.v128, mask_high_u32x4);
    v128_t b_odd_f32x4 = wasm_v128_and(b_bf16_vec.v128, mask_high_u32x4);
    v128_t diff_odd_f32x4 = wasm_f32x4_sub(a_odd_f32x4, b_odd_f32x4);
    sum_f32x4 = wasm_f32x4_relaxed_madd(diff_odd_f32x4, diff_odd_f32x4, sum_f32x4);
    if (count_scalars) goto nk_sqeuclidean_bf16_v128relaxed_cycle;

    *result = nk_reduce_add_f32x4_v128_(sum_f32x4);
}

#pragma endregion F16 and BF16 Floats

#pragma region FP8 Floats

NUMKONG_INLINE void nk_squared_distance_e4m3_v128relaxed_(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                          nk_f32_t *result) {
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);
    nk_e4m3_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b32_vec_t a_e4m3_vec, b_e4m3_vec;

nk_sqeuclidean_e4m3_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b8x4_serial_(a_scalars, &a_e4m3_vec, count_scalars);
        nk_partial_load_b8x4_serial_(b_scalars, &b_e4m3_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b32_serial_(a_scalars, &a_e4m3_vec);
        nk_load_b32_serial_(b_scalars, &b_e4m3_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_e4m3x4_to_f32x4_v128relaxed_(a_e4m3_vec);
    nk_b128_vec_t b_f32_vec = nk_e4m3x4_to_f32x4_v128relaxed_(b_e4m3_vec);
    v128_t diff_f32x4 = wasm_f32x4_sub(a_f32_vec.v128, b_f32_vec.v128);
    sum_f32x4 = wasm_f32x4_relaxed_madd(diff_f32x4, diff_f32x4, sum_f32x4);
    if (count_scalars) goto nk_sqeuclidean_e4m3_v128relaxed_cycle;

    *result = nk_reduce_add_f32x4_v128_(sum_f32x4);
}

NUMKONG_INLINE void nk_squared_distance_e5m2_v128relaxed_(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                          nk_f32_t *result) {
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);
    nk_e5m2_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b32_vec_t a_e5m2_vec, b_e5m2_vec;

nk_sqeuclidean_e5m2_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b8x4_serial_(a_scalars, &a_e5m2_vec, count_scalars);
        nk_partial_load_b8x4_serial_(b_scalars, &b_e5m2_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b32_serial_(a_scalars, &a_e5m2_vec);
        nk_load_b32_serial_(b_scalars, &b_e5m2_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_e5m2x4_to_f32x4_v128_(a_e5m2_vec);
    nk_b128_vec_t b_f32_vec = nk_e5m2x4_to_f32x4_v128_(b_e5m2_vec);
    v128_t diff_f32x4 = wasm_f32x4_sub(a_f32_vec.v128, b_f32_vec.v128);
    sum_f32x4 = wasm_f32x4_relaxed_madd(diff_f32x4, diff_f32x4, sum_f32x4);
    if (count_scalars) goto nk_sqeuclidean_e5m2_v128relaxed_cycle;

    *result = nk_reduce_add_f32x4_v128_(sum_f32x4);
}

NUMKONG_INLINE void nk_squared_distance_e2m3_v128relaxed_(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                          nk_f32_t *result) {
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);
    nk_e2m3_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b32_vec_t a_e2m3_vec, b_e2m3_vec;

nk_sqeuclidean_e2m3_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b8x4_serial_(a_scalars, &a_e2m3_vec, count_scalars);
        nk_partial_load_b8x4_serial_(b_scalars, &b_e2m3_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b32_serial_(a_scalars, &a_e2m3_vec);
        nk_load_b32_serial_(b_scalars, &b_e2m3_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_e2m3x4_to_f32x4_v128_(a_e2m3_vec);
    nk_b128_vec_t b_f32_vec = nk_e2m3x4_to_f32x4_v128_(b_e2m3_vec);
    v128_t diff_f32x4 = wasm_f32x4_sub(a_f32_vec.v128, b_f32_vec.v128);
    sum_f32x4 = wasm_f32x4_relaxed_madd(diff_f32x4, diff_f32x4, sum_f32x4);
    if (count_scalars) goto nk_sqeuclidean_e2m3_v128relaxed_cycle;

    *result = nk_reduce_add_f32x4_v128_(sum_f32x4);
}

NUMKONG_INLINE void nk_squared_distance_e3m2_v128relaxed_(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                          nk_f32_t *result) {
    v128_t sum_f32x4 = wasm_f32x4_splat(0.0f);
    nk_e3m2_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b32_vec_t a_e3m2_vec, b_e3m2_vec;

nk_sqeuclidean_e3m2_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b8x4_serial_(a_scalars, &a_e3m2_vec, count_scalars);
        nk_partial_load_b8x4_serial_(b_scalars, &b_e3m2_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b32_serial_(a_scalars, &a_e3m2_vec);
        nk_load_b32_serial_(b_scalars, &b_e3m2_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_e3m2x4_to_f32x4_v128_(a_e3m2_vec);
    nk_b128_vec_t b_f32_vec = nk_e3m2x4_to_f32x4_v128_(b_e3m2_vec);
    v128_t diff_f32x4 = wasm_f32x4_sub(a_f32_vec.v128, b_f32_vec.v128);
    sum_f32x4 = wasm_f32x4_relaxed_madd(diff_f32x4, diff_f32x4, sum_f32x4);
    if (count_scalars) goto nk_sqeuclidean_e3m2_v128relaxed_cycle;

    *result = nk_reduce_add_f32x4_v128_(sum_f32x4);
}

#pragma endregion FP8 Floats

#pragma region I8 and U8 Integers

/**
 *  @brief Σa · b, Σa · a and Σb · b of two u8 vectors in one pass, shared by the u8 distances.
 *
 *  Bias u8 [0,255] → i8 [-128,127] via XOR 0x80, then use the i8 magnitude+sign
 *  decomposition for saturation-safe relaxed_dot.
 *
 *  The XOR-only approach (passing raw u8 as first operand) causes vpmaddubsw saturation:
 *  u8*i8 pairwise sums can reach 64770, exceeding i16 max (32767).
 *  Biasing first ensures i8*u7 products stay in [-16256, 16129], pairs in [-32512, 32258].
 *
 *  Let a' = a - 128 and b' = b - 128, via XOR 0x80. The biased dots come from relaxed_dot with the
 *  i7 magnitude trick, and the true unsigned dots are recovered from them:
 *
 *  @verbatim
 *  a'·b' = relaxed_dot(a', b'&0x7F) - 128·Σ(a'[i] where b'[i]<0)
 *  a·b = a'·b' + 128·(Σa + Σb) - n·16384
 *  a·a = a'·a' + 256·Σa - n·16384
 *  b·b = b'·b' + 256·Σb - n·16384
 *  @endverbatim
 */
NUMKONG_INLINE void nk_dots_triple_u8_v128relaxed_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_i64_t *dot_ab,
                                                   nk_i64_t *dot_aa, nk_i64_t *dot_bb) {
    nk_i64_t biased_ab = 0, biased_aa = 0, biased_bb = 0;
    nk_i64_t sum_a_total = 0, sum_b_total = 0;
    v128_t dot_ab_i32x4 = wasm_i32x4_splat(0), dot_aa_i32x4 = wasm_i32x4_splat(0), dot_bb_i32x4 = wasm_i32x4_splat(0);
    v128_t corr_ab_i16x8 = wasm_i16x8_splat(0), corr_aa_i16x8 = wasm_i16x8_splat(0),
           corr_bb_i16x8 = wasm_i16x8_splat(0);
    v128_t sum_a_u16x8 = wasm_u16x8_splat(0), sum_b_u16x8 = wasm_u16x8_splat(0);
    v128_t a_u8x16, b_u8x16;
    nk_size_t cycle = 0, count_padded = 0;

nk_dots_triple_u8_v128relaxed_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_v128_(a, &a_vec, n);
        nk_partial_load_b8x16_v128_(b, &b_vec, n);
        a_u8x16 = a_vec.v128;
        b_u8x16 = b_vec.v128;
        n = 0;
    }
    else {
        a_u8x16 = wasm_v128_load(a);
        b_u8x16 = wasm_v128_load(b);
        a += 16, b += 16, n -= 16;
    }
    count_padded += 16;

    // Bias to signed: a' = a ^ 0x80, b' = b ^ 0x80
    v128_t a_i8x16 = wasm_v128_xor(a_u8x16, wasm_i8x16_splat((char)0x80));
    v128_t b_i8x16 = wasm_v128_xor(b_u8x16, wasm_i8x16_splat((char)0x80));

    // Clear sign bit to get 7-bit unsigned magnitudes
    v128_t a_7bit_u8x16 = wasm_v128_and(a_i8x16, wasm_i8x16_splat(0x7F));
    v128_t b_7bit_u8x16 = wasm_v128_and(b_i8x16, wasm_i8x16_splat(0x7F));

    // Negative masks for correction
    v128_t a_neg_mask_i8x16 = wasm_i8x16_lt(a_i8x16, wasm_i8x16_splat(0));
    v128_t b_neg_mask_i8x16 = wasm_i8x16_lt(b_i8x16, wasm_i8x16_splat(0));

    // Three relaxed_dot calls on biased values
    dot_ab_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_i8x16, b_7bit_u8x16, dot_ab_i32x4);
    dot_aa_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_i8x16, a_7bit_u8x16, dot_aa_i32x4);
    dot_bb_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(b_i8x16, b_7bit_u8x16, dot_bb_i32x4);

    // Accumulate corrections in i16, one widening per block instead of two
    v128_t a_where_b_neg_i8x16 = wasm_v128_and(a_i8x16, b_neg_mask_i8x16);
    v128_t a_where_a_neg_i8x16 = wasm_v128_and(a_i8x16, a_neg_mask_i8x16);
    v128_t b_where_b_neg_i8x16 = wasm_v128_and(b_i8x16, b_neg_mask_i8x16);
    corr_ab_i16x8 = wasm_i16x8_add(corr_ab_i16x8, wasm_i16x8_extadd_pairwise_i8x16(a_where_b_neg_i8x16));
    corr_aa_i16x8 = wasm_i16x8_add(corr_aa_i16x8, wasm_i16x8_extadd_pairwise_i8x16(a_where_a_neg_i8x16));
    corr_bb_i16x8 = wasm_i16x8_add(corr_bb_i16x8, wasm_i16x8_extadd_pairwise_i8x16(b_where_b_neg_i8x16));

    // Unsigned sums for final unbias correction
    sum_a_u16x8 = wasm_i16x8_add(sum_a_u16x8, wasm_u16x8_extadd_pairwise_u8x16(a_u8x16));
    sum_b_u16x8 = wasm_i16x8_add(sum_b_u16x8, wasm_u16x8_extadd_pairwise_u8x16(b_u8x16));

    // Deferred widening: i16/u16 → i32/u32 once per window of 127 blocks, as the largest i16 lane
    // reaches 127 × 254 = 32258 < 32767
    if (++cycle == 127 || !n) {
        v128_t corr_ab_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(corr_ab_i16x8);
        v128_t corr_aa_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(corr_aa_i16x8);
        v128_t corr_bb_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(corr_bb_i16x8);
        v128_t sum_a_u32x4 = wasm_u32x4_extadd_pairwise_u16x8(sum_a_u16x8);
        v128_t sum_b_u32x4 = wasm_u32x4_extadd_pairwise_u16x8(sum_b_u16x8);
        biased_ab += nk_reduce_add_i32x4_v128_(dot_ab_i32x4) - 128LL * nk_reduce_add_i32x4_v128_(corr_ab_i32x4);
        biased_aa += nk_reduce_add_i32x4_v128_(dot_aa_i32x4) - 128LL * nk_reduce_add_i32x4_v128_(corr_aa_i32x4);
        biased_bb += nk_reduce_add_i32x4_v128_(dot_bb_i32x4) - 128LL * nk_reduce_add_i32x4_v128_(corr_bb_i32x4);
        sum_a_total += nk_reduce_add_u32x4_v128_(sum_a_u32x4);
        sum_b_total += nk_reduce_add_u32x4_v128_(sum_b_u32x4);
        dot_ab_i32x4 = dot_aa_i32x4 = dot_bb_i32x4 = wasm_i32x4_splat(0);
        corr_ab_i16x8 = corr_aa_i16x8 = corr_bb_i16x8 = wasm_i16x8_splat(0);
        sum_a_u16x8 = sum_b_u16x8 = wasm_u16x8_splat(0);
        cycle = 0;
    }
    if (n) goto nk_dots_triple_u8_v128relaxed_cycle;

    // Recover true unsigned dots from biased, each padding zero biased to -128 like a real one:
    //     a · b = (a-128) · (b-128) + 128 · Σa + 128 · Σb - count_padded · 16384
    //     a · a = (a-128) · (a-128) + 256 · Σa - count_padded · 16384
    //     b · b = (b-128) · (b-128) + 256 · Σb - count_padded · 16384
    nk_i64_t n_correction = (nk_i64_t)count_padded * 16384LL;
    *dot_ab = biased_ab + 128LL * (sum_a_total + sum_b_total) - n_correction;
    *dot_aa = biased_aa + 256LL * sum_a_total - n_correction;
    *dot_bb = biased_bb + 256LL * sum_b_total - n_correction;
}

NUMKONG_INLINE void nk_squared_distance_u8_v128relaxed_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n,
                                                        nk_u32_t *result) {
    nk_i64_t dot_ab, dot_aa, dot_bb; // |a-b|² = a · a + b · b - 2 · a · b, exact integers from one sign-split pass
    nk_dots_triple_u8_v128relaxed_(a, b, n, &dot_ab, &dot_aa, &dot_bb);

    *result = (nk_u32_t)(dot_aa + dot_bb - 2 * dot_ab);
}

/**
 *  @brief Σa · b, Σa · a and Σb · b of two i8 vectors in one pass, shared by the i8 distances.
 *
 *  Uses the same relaxed_dot decomposition as nk_dot_i8_v128relaxed:
 *    a · b = relaxed_dot(a, b&0x7F) - 128 · Σ(a[i] where b[i]<0)
 *    a · a = relaxed_dot(a, a&0x7F) - 128 · Σ(a[i] where a[i]<0)
 *    b · b = relaxed_dot(b, b&0x7F) - 128 · Σ(b[i] where b[i]<0)
 */
NUMKONG_INLINE void nk_dots_triple_i8_v128relaxed_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i64_t *dot_ab,
                                                   nk_i64_t *dot_aa, nk_i64_t *dot_bb) {
    nk_i64_t dot_ab_total = 0, dot_aa_total = 0, dot_bb_total = 0;
    nk_i64_t corr_ab_total = 0, corr_aa_total = 0, corr_bb_total = 0;
    v128_t dot_ab_i32x4 = wasm_i32x4_splat(0), dot_aa_i32x4 = wasm_i32x4_splat(0), dot_bb_i32x4 = wasm_i32x4_splat(0);
    v128_t corr_ab_i16x8 = wasm_i16x8_splat(0), corr_aa_i16x8 = wasm_i16x8_splat(0),
           corr_bb_i16x8 = wasm_i16x8_splat(0);
    v128_t a_i8x16, b_i8x16;
    nk_size_t cycle = 0;

nk_dots_triple_i8_v128relaxed_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_v128_(a, &a_vec, n);
        nk_partial_load_b8x16_v128_(b, &b_vec, n);
        a_i8x16 = a_vec.v128;
        b_i8x16 = b_vec.v128;
        n = 0;
    }
    else {
        a_i8x16 = wasm_v128_load(a);
        b_i8x16 = wasm_v128_load(b);
        a += 16, b += 16, n -= 16;
    }

    // Clear sign bit to get 7-bit unsigned magnitudes
    v128_t a_7bit_u8x16 = wasm_v128_and(a_i8x16, wasm_i8x16_splat(0x7F));
    v128_t b_7bit_u8x16 = wasm_v128_and(b_i8x16, wasm_i8x16_splat(0x7F));

    // Negative masks for correction
    v128_t a_neg_mask_i8x16 = wasm_i8x16_lt(a_i8x16, wasm_i8x16_splat(0));
    v128_t b_neg_mask_i8x16 = wasm_i8x16_lt(b_i8x16, wasm_i8x16_splat(0));

    // Three relaxed_dot calls
    dot_ab_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_i8x16, b_7bit_u8x16, dot_ab_i32x4);
    dot_aa_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a_i8x16, a_7bit_u8x16, dot_aa_i32x4);
    dot_bb_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(b_i8x16, b_7bit_u8x16, dot_bb_i32x4);

    // Accumulate corrections in i16, one widening per block instead of two
    v128_t a_where_b_neg_i8x16 = wasm_v128_and(a_i8x16, b_neg_mask_i8x16);
    v128_t a_where_a_neg_i8x16 = wasm_v128_and(a_i8x16, a_neg_mask_i8x16);
    v128_t b_where_b_neg_i8x16 = wasm_v128_and(b_i8x16, b_neg_mask_i8x16);
    corr_ab_i16x8 = wasm_i16x8_add(corr_ab_i16x8, wasm_i16x8_extadd_pairwise_i8x16(a_where_b_neg_i8x16));
    corr_aa_i16x8 = wasm_i16x8_add(corr_aa_i16x8, wasm_i16x8_extadd_pairwise_i8x16(a_where_a_neg_i8x16));
    corr_bb_i16x8 = wasm_i16x8_add(corr_bb_i16x8, wasm_i16x8_extadd_pairwise_i8x16(b_where_b_neg_i8x16));

    // Deferred widening: i16 → i32 once per window of 127 blocks, as the largest i16 lane magnitude
    // reaches 127 × 254 = 32258 < 32767
    if (++cycle == 127 || !n) {
        v128_t corr_ab_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(corr_ab_i16x8);
        v128_t corr_aa_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(corr_aa_i16x8);
        v128_t corr_bb_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(corr_bb_i16x8);
        dot_ab_total += nk_reduce_add_i32x4_v128_(dot_ab_i32x4);
        dot_aa_total += nk_reduce_add_i32x4_v128_(dot_aa_i32x4);
        dot_bb_total += nk_reduce_add_i32x4_v128_(dot_bb_i32x4);
        corr_ab_total += nk_reduce_add_i32x4_v128_(corr_ab_i32x4);
        corr_aa_total += nk_reduce_add_i32x4_v128_(corr_aa_i32x4);
        corr_bb_total += nk_reduce_add_i32x4_v128_(corr_bb_i32x4);
        dot_ab_i32x4 = dot_aa_i32x4 = dot_bb_i32x4 = wasm_i32x4_splat(0);
        corr_ab_i16x8 = corr_aa_i16x8 = corr_bb_i16x8 = wasm_i16x8_splat(0);
        cycle = 0;
    }
    if (n) goto nk_dots_triple_i8_v128relaxed_cycle;

    // Apply correction: true_dot = relaxed_dot - 128 × correction
    *dot_ab = dot_ab_total - 128LL * corr_ab_total;
    *dot_aa = dot_aa_total - 128LL * corr_aa_total;
    *dot_bb = dot_bb_total - 128LL * corr_bb_total;
}

NUMKONG_INLINE void nk_squared_distance_i8_v128relaxed_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n,
                                                        nk_u32_t *result) {
    nk_i64_t dot_ab, dot_aa, dot_bb; // |a-b|² = a · a + b · b - 2 · a · b, exact integers from one sign-split pass
    nk_dots_triple_i8_v128relaxed_(a, b, n, &dot_ab, &dot_aa, &dot_bb);

    *result = (nk_u32_t)(dot_aa + dot_bb - 2 * dot_ab);
}

#pragma endregion I8 and U8 Integers

/** One pass over two NVFP4 rows: their dot in every lane of @p dots_vec, the first's squared norm
 *  in @p a_norm and the second's in every lane of @p b_norms_vec, each times its tensor scales. */
NUMKONG_INLINE void nk_dot_with_norms_nvfp4_v128relaxed_(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b,
                                                         nk_size_t n, nk_b128_vec_t *dots_vec, nk_f32_t *a_norm,
                                                         nk_b128_vec_t *b_norms_vec) {
    nk_dot_state_nvfp4x128_v128relaxed_t dot_state, a_state, b_state;
    nk_dot_operand_nvfp4x128_v128relaxed_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_init_nvfp4x128_v128relaxed(&dot_state), nk_dot_init_nvfp4x128_v128relaxed(&a_state),
        nk_dot_init_nvfp4x128_v128relaxed(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_update_nvfp4x128_v128relaxed(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_update_nvfp4x128_v128relaxed(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_update_nvfp4x128_v128relaxed(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_finalize_nvfp4x128_v128relaxed(&dot_state, &a_state, &b_state, &dot_state, n, &sums_vec);
    nk_f32_t const dot = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    nk_f32_t const b_norm = nk_f32_tensor_scaled_serial_(sums_vec.f32s[2], b->tensor_scale, b->tensor_scale);
    *a_norm = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], a->tensor_scale, a->tensor_scale);
    dots_vec->f32s[0] = dots_vec->f32s[1] = dots_vec->f32s[2] = dots_vec->f32s[3] = dot;
    b_norms_vec->f32s[0] = b_norms_vec->f32s[1] = b_norms_vec->f32s[2] = b_norms_vec->f32s[3] = b_norm;
}

/** The squared differences of two NVFP4 rows, subtracting before squaring, in @p squares. Returns
 *  zero when their tensor scales leave the folding window of @c nk_nvfp4_difference_factors_. */
NUMKONG_INLINE int nk_nvfp4_squared_differences_v128relaxed_(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b,
                                                             nk_size_t n, nk_f32_t *squares) {
    nk_f32_t a_factor, b_factor;
    nk_nvfp4_difference_t const mode = nk_nvfp4_difference_factors_(a->tensor_scale, b->tensor_scale, &a_factor,
                                                                    &b_factor);
    if (mode == nk_nvfp4_difference_three_dot_k) return 0;
    nk_dot_operand_nvfp4x128_v128relaxed_t a_operand, b_operand;
    v128_t squares_f32x4 = wasm_f32x4_splat(0);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_v128relaxed_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_update_differences_nvfp4x128_v128relaxed(&squares_f32x4, a_operand, b_operand, a_factor, b_factor);
    }
    // Elements held at 2⁻⁷ of their values square to 2⁻¹⁴ of theirs
    nk_f32_t const sum = (wasm_f32x4_extract_lane(squares_f32x4, 0) + wasm_f32x4_extract_lane(squares_f32x4, 1) +
                          wasm_f32x4_extract_lane(squares_f32x4, 2) + wasm_f32x4_extract_lane(squares_f32x4, 3)) *
                         16384.0f;
    *squares = mode == nk_nvfp4_difference_equal_k ? nk_f32_tensor_scaled_serial_(sum, a->tensor_scale, a->tensor_scale)
                                                   : sum;
    return mode;
}

/** The angular distance from a dot and two squared norms, summed relative to powers of two; a
 *  decoder's scaling of the values cancels. */
NUMKONG_INLINE nk_f32_t nk_angular_from_wide_f32_v128relaxed_(nk_dot_state_ue8m0_v128relaxed_t const *dot_state,
                                                              nk_dot_state_ue8m0_v128relaxed_t const *a_state,
                                                              nk_dot_state_ue8m0_v128relaxed_t const *b_state,
                                                              nk_size_t n) {
    nk_b128_vec_t sums_vec, exponents_vec, dots_vec;
    nk_dot_finalize_ue8m0_v128relaxed(dot_state, a_state, b_state, dot_state, n, &sums_vec, &exponents_vec);
    // Norm exponents are twice a code less 127, so they halve exactly
    nk_i32_t const row = exponents_vec.i32s[1] / 2, column = exponents_vec.i32s[2] / 2;
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_f32_t const column_norms[4] = {sums_vec.f32s[2], sums_vec.f32s[2], sums_vec.f32s[2], sums_vec.f32s[2]};
    dots_vec.f32s[0] = dots_vec.f32s[1] = dots_vec.f32s[2] = dots_vec.f32s[3] = sums_vec.f32s[0];
    nk_dot_f32x4_from_relative_v128relaxed_(&dots_vec, 1, exponents_vec.i32s[0] - row - column, lanes, 0,
                                            sums_vec.f32s);
    nk_angular_f32x4_from_relative_v128relaxed_(&dots_vec, 1, 0, lanes, sums_vec.f32s[1], column_norms);
    return dots_vec.f32s[0];
}

/** The Euclidean distance from squared differences summed relative to powers of two, @p lift
 *  undoing the power of two a decoder's scaling adds to the squares. */
NUMKONG_INLINE nk_f32_t nk_euclidean_from_wide_f32_v128relaxed_(nk_dot_state_ue8m0_v128relaxed_t const *state,
                                                                nk_size_t n, nk_i32_t lift) {
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_finalize_ue8m0_v128relaxed(state, state, state, state, n, &sums_vec, &exponents_vec);
    // The exponent and the lift are even, so the root halves them exactly
    sums_vec.v128 = wasm_f32x4_sqrt(sums_vec.v128);
    nk_dot_f32x4_from_relative_v128relaxed_(&sums_vec, 1, (exponents_vec.i32s[0] + lift) / 2, lanes, 0, sums_vec.f32s);
    return sums_vec.f32s[0];
}

/** The squared Euclidean distance from the same state, without the root. */
NUMKONG_INLINE nk_f32_t nk_sqeuclidean_from_wide_f32_v128relaxed_(nk_dot_state_ue8m0_v128relaxed_t const *state,
                                                                  nk_size_t n, nk_i32_t lift) {
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_finalize_ue8m0_v128relaxed(state, state, state, state, n, &sums_vec, &exponents_vec);
    nk_dot_f32x4_from_relative_v128relaxed_(&sums_vec, 1, exponents_vec.i32s[0] + lift, lanes, 0, sums_vec.f32s);
    return sums_vec.f32s[0];
}

/** Accumulates the squared differences of two rows in @p state. */
NUMKONG_INLINE void nk_mxfp4_squared_differences_v128relaxed_(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b,
                                                              nk_size_t n, nk_dot_state_ue8m0_v128relaxed_t *state) {
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_update_differences_ue8m0_f32x128_v128relaxed(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp4_squared_differences_v128relaxed_ */
NUMKONG_INLINE void nk_mxfp6e2m3_squared_differences_v128relaxed_(nk_mxfp6e2m3_cref_t const *a,
                                                                  nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                                                  nk_dot_state_ue8m0_v128relaxed_t *state) {
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_update_differences_ue8m0_f32x128_v128relaxed(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp4_squared_differences_v128relaxed_ */
NUMKONG_INLINE void nk_mxfp6e3m2_squared_differences_v128relaxed_(nk_mxfp6e3m2_cref_t const *a,
                                                                  nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                                                  nk_dot_state_ue8m0_v128relaxed_t *state) {
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_update_differences_ue8m0_f32x128_v128relaxed(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp4_squared_differences_v128relaxed_ */
NUMKONG_INLINE void nk_mxfp8e4m3_squared_differences_v128relaxed_(nk_mxfp8e4m3_cref_t const *a,
                                                                  nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                                                  nk_dot_state_ue8m0_v128relaxed_t *state) {
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_update_differences_ue8m0_f32x128_v128relaxed(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp4_squared_differences_v128relaxed_ */
NUMKONG_INLINE void nk_mxfp8e5m2_squared_differences_v128relaxed_(nk_mxfp8e5m2_cref_t const *a,
                                                                  nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                                                  nk_dot_state_ue8m0_v128relaxed_t *state) {
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_update_differences_ue8m0_f32x128_v128relaxed(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

#if NUMKONG_TARGET_V128RELAXED
#if NUMKONG_FAMILY_SPATIAL

#pragma region F32 and F64 Floats

NUMKONG_API nk_status_t nk_sqeuclidean_f32_v128relaxed(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f32_v128relaxed_(a, b, n, result);

    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_f64_v128relaxed(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f64_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f32_v128relaxed(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t l2sq;
    nk_squared_distance_f32_v128relaxed_(a, b, n, &l2sq);
    *result = wasm_f64x2_extract_lane(wasm_f64x2_sqrt(wasm_f64x2_splat(l2sq)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f64_v128relaxed(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t l2sq;
    nk_squared_distance_f64_v128relaxed_(a, b, n, &l2sq);
    *result = nk_euclidean_recompute_f64_serial_(a, b, n,
                                                 wasm_f64x2_extract_lane(wasm_f64x2_sqrt(wasm_f64x2_splat(l2sq)), 0));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f32_v128relaxed(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // F32 → F64 upcast for numerical stability
    v128_t ab_f64x2 = wasm_f64x2_splat(0.0);
    v128_t a2_f64x2 = wasm_f64x2_splat(0.0);
    v128_t b2_f64x2 = wasm_f64x2_splat(0.0);
    nk_f32_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b64_vec_t a_f32_vec, b_f32_vec;

nk_angular_f32_v128relaxed_cycle:
    if (count_scalars < 2) {
        nk_partial_load_b32x2_serial_(a_scalars, &a_f32_vec, count_scalars);
        nk_partial_load_b32x2_serial_(b_scalars, &b_f32_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b64_serial_(a_scalars, &a_f32_vec);
        nk_load_b64_serial_(b_scalars, &b_f32_vec);
        a_scalars += 2, b_scalars += 2, count_scalars -= 2;
    }

    // Upcast F32x2 → F64x2 for high-precision accumulation
    v128_t a_f32x2 = wasm_i64x2_splat(a_f32_vec.u64);
    v128_t b_f32x2 = wasm_i64x2_splat(b_f32_vec.u64);
    v128_t a_f64x2 = wasm_f64x2_promote_low_f32x4(a_f32x2);
    v128_t b_f64x2 = wasm_f64x2_promote_low_f32x4(b_f32x2);

    // Accumulate: ab += a · b, a2 += a · a, b2 += b · b
    ab_f64x2 = wasm_f64x2_relaxed_madd(a_f64x2, b_f64x2, ab_f64x2);
    a2_f64x2 = wasm_f64x2_relaxed_madd(a_f64x2, a_f64x2, a2_f64x2);
    b2_f64x2 = wasm_f64x2_relaxed_madd(b_f64x2, b_f64x2, b2_f64x2);
    if (count_scalars) goto nk_angular_f32_v128relaxed_cycle;

    // Reduce and normalize using F64 arithmetic
    nk_f64_t ab_f64 = nk_reduce_add_f64x2_v128_(ab_f64x2);
    nk_f64_t a2_f64 = nk_reduce_add_f64x2_v128_(a2_f64x2);
    nk_f64_t b2_f64 = nk_reduce_add_f64x2_v128_(b2_f64x2);
    *result = nk_angular_normalize_f64_v128_(ab_f64, a2_f64, b2_f64);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f64_v128relaxed(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t ab_f64x2 = wasm_f64x2_splat(0.0), ab_compensation_f64x2 = wasm_f64x2_splat(0.0);
    v128_t a2_f64x2 = wasm_f64x2_splat(0.0), a2_compensation_f64x2 = wasm_f64x2_splat(0.0);
    v128_t b2_f64x2 = wasm_f64x2_splat(0.0), b2_compensation_f64x2 = wasm_f64x2_splat(0.0);
    nk_f64_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b128_vec_t a_vec, b_vec;

nk_angular_f64_v128relaxed_cycle:
    if (count_scalars < 2) {
        nk_partial_load_b64x2_serial_(a_scalars, &a_vec, count_scalars);
        nk_partial_load_b64x2_serial_(b_scalars, &b_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b128_v128_(a_scalars, &a_vec);
        nk_load_b128_v128_(b_scalars, &b_vec);
        a_scalars += 2, b_scalars += 2, count_scalars -= 2;
    }

    nk_dot2_f64x2_v128_(&ab_f64x2, &ab_compensation_f64x2, a_vec.v128, b_vec.v128);
    nk_dot2_f64x2_v128_(&a2_f64x2, &a2_compensation_f64x2, a_vec.v128, a_vec.v128);
    nk_dot2_f64x2_v128_(&b2_f64x2, &b2_compensation_f64x2, b_vec.v128, b_vec.v128);
    if (count_scalars) goto nk_angular_f64_v128relaxed_cycle;

    nk_f64_t ab = nk_dot_stable_sum_f64x2_v128_(ab_f64x2, ab_compensation_f64x2);
    nk_f64_t a2 = nk_dot_stable_sum_f64x2_v128_(a2_f64x2, a2_compensation_f64x2);
    nk_f64_t b2 = nk_dot_stable_sum_f64x2_v128_(b2_f64x2, b2_compensation_f64x2);

    *result = nk_angular_normalize_f64_v128_(ab, a2, b2);
    return nk_success_k;
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

NUMKONG_API nk_status_t nk_sqeuclidean_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f16_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t l2sq;
    nk_squared_distance_f16_v128relaxed_(a, b, n, &l2sq);
    *result = wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat(l2sq)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t ab_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t a2_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t b2_f32x4 = wasm_f32x4_splat(0.0f);
    nk_f16_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b64_vec_t a_f16_vec, b_f16_vec;

nk_angular_f16_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b16x4_serial_(a_scalars, &a_f16_vec, count_scalars);
        nk_partial_load_b16x4_serial_(b_scalars, &b_f16_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b64_serial_(a_scalars, &a_f16_vec);
        nk_load_b64_serial_(b_scalars, &b_f16_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }

    // Convert f16 → f32
    nk_b128_vec_t a_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(a_f16_vec);
    nk_b128_vec_t b_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(b_f16_vec);

    // Triple accumulation: ab, a², b²
    ab_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, b_f32_vec.v128, ab_f32x4);
    a2_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, a_f32_vec.v128, a2_f32x4);
    b2_f32x4 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, b_f32_vec.v128, b2_f32x4);

    if (count_scalars) goto nk_angular_f16_v128relaxed_cycle;

    // Reduce accumulators
    nk_f32_t ab = nk_reduce_add_f32x4_v128_(ab_f32x4);
    nk_f32_t a2 = nk_reduce_add_f32x4_v128_(a2_f32x4);
    nk_f32_t b2 = nk_reduce_add_f32x4_v128_(b2_f32x4);

    *result = nk_angular_normalize_f32_v128_(ab, a2, b2);

    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_bf16_v128relaxed(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_bf16_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_bf16_v128relaxed(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t l2sq;
    nk_squared_distance_bf16_v128relaxed_(a, b, n, &l2sq);
    *result = nk_euclidean_recompute_bf16_serial_(a, b, n,
                                                  wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat(l2sq)), 0));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_bf16_v128relaxed(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t ab_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t a2_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t b2_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t mask_high_u32x4 = wasm_i32x4_splat((int)0xFFFF0000);
    nk_bf16_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b128_vec_t a_bf16_vec, b_bf16_vec;

nk_angular_bf16_v128relaxed_cycle:
    if (count_scalars < 8) {
        nk_partial_load_b16x8_serial_(a_scalars, &a_bf16_vec, count_scalars);
        nk_partial_load_b16x8_serial_(b_scalars, &b_bf16_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b128_v128_(a_scalars, &a_bf16_vec);
        nk_load_b128_v128_(b_scalars, &b_bf16_vec);
        a_scalars += 8, b_scalars += 8, count_scalars -= 8;
    }
    v128_t a_even_f32x4 = wasm_i32x4_shl(a_bf16_vec.v128, 16);
    v128_t b_even_f32x4 = wasm_i32x4_shl(b_bf16_vec.v128, 16);
    ab_f32x4 = wasm_f32x4_relaxed_madd(a_even_f32x4, b_even_f32x4, ab_f32x4);
    a2_f32x4 = wasm_f32x4_relaxed_madd(a_even_f32x4, a_even_f32x4, a2_f32x4);
    b2_f32x4 = wasm_f32x4_relaxed_madd(b_even_f32x4, b_even_f32x4, b2_f32x4);
    v128_t a_odd_f32x4 = wasm_v128_and(a_bf16_vec.v128, mask_high_u32x4);
    v128_t b_odd_f32x4 = wasm_v128_and(b_bf16_vec.v128, mask_high_u32x4);
    ab_f32x4 = wasm_f32x4_relaxed_madd(a_odd_f32x4, b_odd_f32x4, ab_f32x4);
    a2_f32x4 = wasm_f32x4_relaxed_madd(a_odd_f32x4, a_odd_f32x4, a2_f32x4);
    b2_f32x4 = wasm_f32x4_relaxed_madd(b_odd_f32x4, b_odd_f32x4, b2_f32x4);
    if (count_scalars) goto nk_angular_bf16_v128relaxed_cycle;

    nk_f32_t ab = nk_reduce_add_f32x4_v128_(ab_f32x4);
    nk_f32_t a2 = nk_reduce_add_f32x4_v128_(a2_f32x4);
    nk_f32_t b2 = nk_reduce_add_f32x4_v128_(b2_f32x4);

    *result = nk_angular_recompute_bf16_serial_(a, b, n, a2, b2, nk_angular_normalize_f32_v128_(ab, a2, b2));
    return nk_success_k;
}

#pragma endregion F16 and BF16 Floats

#pragma region FP8 Floats

NUMKONG_API nk_status_t nk_sqeuclidean_e4m3_v128relaxed(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e4m3_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e4m3_v128relaxed(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e4m3_v128relaxed_(a, b, n, result);
    *result = wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat(*result)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e4m3_v128relaxed(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t ab_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t a2_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t b2_f32x4 = wasm_f32x4_splat(0.0f);
    nk_e4m3_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b32_vec_t a_e4m3_vec, b_e4m3_vec;

nk_angular_e4m3_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b8x4_serial_(a_scalars, &a_e4m3_vec, count_scalars);
        nk_partial_load_b8x4_serial_(b_scalars, &b_e4m3_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b32_serial_(a_scalars, &a_e4m3_vec);
        nk_load_b32_serial_(b_scalars, &b_e4m3_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_e4m3x4_to_f32x4_v128relaxed_(a_e4m3_vec);
    nk_b128_vec_t b_f32_vec = nk_e4m3x4_to_f32x4_v128relaxed_(b_e4m3_vec);
    ab_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, b_f32_vec.v128, ab_f32x4);
    a2_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, a_f32_vec.v128, a2_f32x4);
    b2_f32x4 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, b_f32_vec.v128, b2_f32x4);
    if (count_scalars) goto nk_angular_e4m3_v128relaxed_cycle;

    nk_f32_t ab = nk_reduce_add_f32x4_v128_(ab_f32x4);
    nk_f32_t a2 = nk_reduce_add_f32x4_v128_(a2_f32x4);
    nk_f32_t b2 = nk_reduce_add_f32x4_v128_(b2_f32x4);

    *result = nk_angular_normalize_f32_v128_(ab, a2, b2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e5m2_v128relaxed(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e5m2_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e5m2_v128relaxed(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e5m2_v128relaxed_(a, b, n, result);
    *result = wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat(*result)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e5m2_v128relaxed(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t ab_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t a2_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t b2_f32x4 = wasm_f32x4_splat(0.0f);
    nk_e5m2_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b32_vec_t a_e5m2_vec, b_e5m2_vec;

nk_angular_e5m2_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b8x4_serial_(a_scalars, &a_e5m2_vec, count_scalars);
        nk_partial_load_b8x4_serial_(b_scalars, &b_e5m2_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b32_serial_(a_scalars, &a_e5m2_vec);
        nk_load_b32_serial_(b_scalars, &b_e5m2_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_e5m2x4_to_f32x4_v128_(a_e5m2_vec);
    nk_b128_vec_t b_f32_vec = nk_e5m2x4_to_f32x4_v128_(b_e5m2_vec);
    ab_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, b_f32_vec.v128, ab_f32x4);
    a2_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, a_f32_vec.v128, a2_f32x4);
    b2_f32x4 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, b_f32_vec.v128, b2_f32x4);
    if (count_scalars) goto nk_angular_e5m2_v128relaxed_cycle;

    nk_f32_t ab = nk_reduce_add_f32x4_v128_(ab_f32x4);
    nk_f32_t a2 = nk_reduce_add_f32x4_v128_(a2_f32x4);
    nk_f32_t b2 = nk_reduce_add_f32x4_v128_(b2_f32x4);

    *result = nk_angular_normalize_f32_v128_(ab, a2, b2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e2m3_v128relaxed(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e2m3_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e2m3_v128relaxed(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e2m3_v128relaxed_(a, b, n, result);
    *result = wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat(*result)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e2m3_v128relaxed(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t ab_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t a2_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t b2_f32x4 = wasm_f32x4_splat(0.0f);
    nk_e2m3_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b32_vec_t a_e2m3_vec, b_e2m3_vec;

nk_angular_e2m3_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b8x4_serial_(a_scalars, &a_e2m3_vec, count_scalars);
        nk_partial_load_b8x4_serial_(b_scalars, &b_e2m3_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b32_serial_(a_scalars, &a_e2m3_vec);
        nk_load_b32_serial_(b_scalars, &b_e2m3_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_e2m3x4_to_f32x4_v128_(a_e2m3_vec);
    nk_b128_vec_t b_f32_vec = nk_e2m3x4_to_f32x4_v128_(b_e2m3_vec);
    ab_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, b_f32_vec.v128, ab_f32x4);
    a2_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, a_f32_vec.v128, a2_f32x4);
    b2_f32x4 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, b_f32_vec.v128, b2_f32x4);
    if (count_scalars) goto nk_angular_e2m3_v128relaxed_cycle;

    nk_f32_t ab = nk_reduce_add_f32x4_v128_(ab_f32x4);
    nk_f32_t a2 = nk_reduce_add_f32x4_v128_(a2_f32x4);
    nk_f32_t b2 = nk_reduce_add_f32x4_v128_(b2_f32x4);

    *result = nk_angular_normalize_f32_v128_(ab, a2, b2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e3m2_v128relaxed(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e3m2_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e3m2_v128relaxed(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                      nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e3m2_v128relaxed_(a, b, n, result);
    *result = wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat(*result)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e3m2_v128relaxed(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t ab_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t a2_f32x4 = wasm_f32x4_splat(0.0f);
    v128_t b2_f32x4 = wasm_f32x4_splat(0.0f);
    nk_e3m2_t const *a_scalars = a, *b_scalars = b;
    nk_size_t count_scalars = n;
    nk_b32_vec_t a_e3m2_vec, b_e3m2_vec;

nk_angular_e3m2_v128relaxed_cycle:
    if (count_scalars < 4) {
        nk_partial_load_b8x4_serial_(a_scalars, &a_e3m2_vec, count_scalars);
        nk_partial_load_b8x4_serial_(b_scalars, &b_e3m2_vec, count_scalars);
        count_scalars = 0;
    }
    else {
        nk_load_b32_serial_(a_scalars, &a_e3m2_vec);
        nk_load_b32_serial_(b_scalars, &b_e3m2_vec);
        a_scalars += 4, b_scalars += 4, count_scalars -= 4;
    }
    nk_b128_vec_t a_f32_vec = nk_e3m2x4_to_f32x4_v128_(a_e3m2_vec);
    nk_b128_vec_t b_f32_vec = nk_e3m2x4_to_f32x4_v128_(b_e3m2_vec);
    ab_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, b_f32_vec.v128, ab_f32x4);
    a2_f32x4 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, a_f32_vec.v128, a2_f32x4);
    b2_f32x4 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, b_f32_vec.v128, b2_f32x4);
    if (count_scalars) goto nk_angular_e3m2_v128relaxed_cycle;

    nk_f32_t ab = nk_reduce_add_f32x4_v128_(ab_f32x4);
    nk_f32_t a2 = nk_reduce_add_f32x4_v128_(a2_f32x4);
    nk_f32_t b2 = nk_reduce_add_f32x4_v128_(b2_f32x4);

    *result = nk_angular_normalize_f32_v128_(ab, a2, b2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e2m1_v128relaxed(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n,
                                                        nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    v128_t const lut_i8x16 = wasm_i8x16_const(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    v128_t const mask_u8x16 = wasm_u8x16_splat(0x0F);
    v128_t sum_i32x4 = wasm_i32x4_splat(0);
    nk_b128_vec_t a_vec, b_vec;

nk_sqeuclidean_e2m1_v128relaxed_cycle:
    if (n < 32) {
        nk_partial_load_b8x16_v128_(a, &a_vec, n / NUMKONG_NIBBLES_PER_BYTE);
        nk_partial_load_b8x16_v128_(b, &b_vec, n / NUMKONG_NIBBLES_PER_BYTE);
        n = 0;
    }
    else {
        nk_load_b128_v128_(a, &a_vec);
        nk_load_b128_v128_(b, &b_vec);
        a += 16, b += 16, n -= 32;
    }
    v128_t const a_low_i8x16 = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_v128_and(a_vec.v128, mask_u8x16));
    v128_t const b_low_i8x16 = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_v128_and(b_vec.v128, mask_u8x16));
    v128_t const a_high_i8x16 = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_u8x16_shr(a_vec.v128, 4));
    v128_t const b_high_i8x16 = wasm_i8x16_relaxed_swizzle(lut_i8x16, wasm_u8x16_shr(b_vec.v128, 4));
    v128_t const low_i8x16 = wasm_i8x16_abs(wasm_i8x16_sub(a_low_i8x16, b_low_i8x16));
    v128_t const high_i8x16 = wasm_i8x16_abs(wasm_i8x16_sub(a_high_i8x16, b_high_i8x16));
    sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(low_i8x16, low_i8x16, sum_i32x4);
    sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(high_i8x16, high_i8x16, sum_i32x4);
    if (n) goto nk_sqeuclidean_e2m1_v128relaxed_cycle;

    // Doubled operands make every squared difference 4× too large
    *result = (nk_f32_t)nk_reduce_add_u32x4_v128_(sum_i32x4) * 0.25f;
    return nk_success_k;
}

#pragma endregion FP8 Floats

#pragma region I8 and U8 Integers

NUMKONG_API nk_status_t nk_sqeuclidean_u8_v128relaxed(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_u8_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_u8_v128relaxed(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq;
    nk_squared_distance_u8_v128relaxed_(a, b, n, &distance_sq);
    *result = wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat((nk_f32_t)distance_sq)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_u8_v128relaxed(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_i64_t dot_ab, norm_aa, norm_bb;
    nk_dots_triple_u8_v128relaxed_(a, b, n, &dot_ab, &norm_aa, &norm_bb);

    *result = nk_angular_normalize_f32_v128_((nk_f32_t)dot_ab, (nk_f32_t)norm_aa, (nk_f32_t)norm_bb);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_i8_v128relaxed(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *result,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_i8_v128relaxed_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_i8_v128relaxed(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq;
    nk_squared_distance_i8_v128relaxed_(a, b, n, &distance_sq);
    *result = wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat((nk_f32_t)distance_sq)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_i8_v128relaxed(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_i64_t dot_ab, norm_aa, norm_bb;
    nk_dots_triple_i8_v128relaxed_(a, b, n, &dot_ab, &norm_aa, &norm_bb);
    *result = nk_angular_normalize_f32_v128_((nk_f32_t)dot_ab, (nk_f32_t)norm_aa, (nk_f32_t)norm_bb);
    return nk_success_k;
}

#pragma endregion I8 and U8 Integers

NUMKONG_API nk_status_t nk_angular_nvfp4_v128relaxed(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_b128_vec_t dots_vec, b_norms_vec, results_vec;
    nk_f32_t a_norm;
    nk_dot_with_norms_nvfp4_v128relaxed_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_angular_through_f32_from_dot_v128_(&dots_vec, a_norm, &b_norms_vec, &results_vec);
    *result = results_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_nvfp4_v128relaxed(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    // Three exact-block dots answer when certified; near-equal rows subtract first instead
    nk_b128_vec_t dots_vec, b_norms_vec;
    nk_f32_t a_norm;
    nk_dot_with_norms_nvfp4_v128relaxed_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_f32_t const norms = a_norm + b_norms_vec.f32s[0];
    nk_f32_t squares = norms - 2 * dots_vec.f32s[0];
    if (!nk_nvfp4_three_dot_certified_(squares, norms, n)) nk_nvfp4_squared_differences_v128relaxed_(a, b, n, &squares);
    squares = squares < 0 ? 0 : squares;
    *result = wasm_f32x4_extract_lane(wasm_f32x4_sqrt(wasm_f32x4_splat(squares)), 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_nvfp4_v128relaxed(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    // Three exact-block dots answer when certified; near-equal rows subtract first instead
    nk_b128_vec_t dots_vec, b_norms_vec;
    nk_f32_t a_norm;
    nk_dot_with_norms_nvfp4_v128relaxed_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_f32_t const norms = a_norm + b_norms_vec.f32s[0];
    nk_f32_t squares = norms - 2 * dots_vec.f32s[0];
    if (!nk_nvfp4_three_dot_certified_(squares, norms, n)) nk_nvfp4_squared_differences_v128relaxed_(a, b, n, &squares);
    squares = squares < 0 ? 0 : squares;
    *result = squares;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp4_v128relaxed(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_state_ue8m0_v128relaxed_t dot_state, a_state, b_state;
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(&dot_state), nk_dot_init_ue8m0_v128relaxed(&a_state),
        nk_dot_init_ue8m0_v128relaxed(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp4x128_v128relaxed_(nk_mxfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_update_ue8m0_f32x128_v128relaxed(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_v128relaxed_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp4_v128relaxed(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp4_squared_differences_v128relaxed_(a, b, n, &state);
    // Doubled E2M1 values square to four times their own
    *result = nk_euclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/-2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp4_v128relaxed(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp4_squared_differences_v128relaxed_(a, b, n, &state);
    // Doubled E2M1 values square to four times their own
    *result = nk_sqeuclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/-2);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp6e2m3_v128relaxed(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_state_ue8m0_v128relaxed_t dot_state, a_state, b_state;
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(&dot_state), nk_dot_init_ue8m0_v128relaxed(&a_state),
        nk_dot_init_ue8m0_v128relaxed(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp6e2m3x128_v128relaxed_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_update_ue8m0_f32x128_v128relaxed(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_v128relaxed_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp6e2m3_v128relaxed(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                           nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp6e2m3_squared_differences_v128relaxed_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp6e2m3_v128relaxed(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                             nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp6e2m3_squared_differences_v128relaxed_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp6e3m2_v128relaxed(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_state_ue8m0_v128relaxed_t dot_state, a_state, b_state;
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(&dot_state), nk_dot_init_ue8m0_v128relaxed(&a_state),
        nk_dot_init_ue8m0_v128relaxed(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp6e3m2x128_v128relaxed_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_update_ue8m0_f32x128_v128relaxed(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_v128relaxed_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp6e3m2_v128relaxed(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                           nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp6e3m2_squared_differences_v128relaxed_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp6e3m2_v128relaxed(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                             nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp6e3m2_squared_differences_v128relaxed_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp8e4m3_v128relaxed(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_state_ue8m0_v128relaxed_t dot_state, a_state, b_state;
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(&dot_state), nk_dot_init_ue8m0_v128relaxed(&a_state),
        nk_dot_init_ue8m0_v128relaxed(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e4m3x128_v128relaxed_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_update_ue8m0_f32x128_v128relaxed(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_v128relaxed_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp8e4m3_v128relaxed(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                           nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp8e4m3_squared_differences_v128relaxed_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp8e4m3_v128relaxed(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                             nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp8e4m3_squared_differences_v128relaxed_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp8e5m2_v128relaxed(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_state_ue8m0_v128relaxed_t dot_state, a_state, b_state;
    nk_dot_operand_ue8m0_f32x128_v128relaxed_t a_operand, b_operand;
    nk_dot_init_ue8m0_v128relaxed(&dot_state), nk_dot_init_ue8m0_v128relaxed(&a_state),
        nk_dot_init_ue8m0_v128relaxed(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand,
                                                       active_dimensions);
            nk_partial_load_mxfp8e5m2x128_v128relaxed_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand,
                                                       active_dimensions);
        }
        nk_dot_update_ue8m0_f32x128_v128relaxed(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_update_ue8m0_f32x128_v128relaxed(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_v128relaxed_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp8e5m2_v128relaxed(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                           nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp8e5m2_squared_differences_v128relaxed_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp8e5m2_v128relaxed(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                             nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_state_ue8m0_v128relaxed_t state;
    nk_mxfp8e5m2_squared_differences_v128relaxed_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_v128relaxed_(&state, n, /*lift=*/0);
    return nk_success_k;
}

#endif // NUMKONG_FAMILY_SPATIAL
#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_SPATIAL_V128RELAXED_H
