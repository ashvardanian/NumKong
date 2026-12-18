/**
 *  @file include/numkong/each/v128.h
 *  @author Ash Vardanian
 *  @date September 12, 2026
 *  @brief SIMD-accelerated elementwise arithmetic for WASM.
 *
 *  @sa c/numkong/each.h
 *
 *  Provides WASM SIMD128 implementations of elementwise operations:
 *  - Sum: result[i] = a[i] + b[i]
 *
 *  For dtypes: f32, bf16, i8, u8
 */
#ifndef NUMKONG_EACH_V128_H
#define NUMKONG_EACH_V128_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128_

#include "numkong/types.h"       // `nk_f32_t`
#include "numkong/cast/serial.h" // `nk_load_b64_serial_`
#include "numkong/cast/v128.h" // `nk_bf16x4_to_f32x4_v128_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif

#pragma region F32 Floats

/** Adds @p n F32 values of @p a and @p b into @p result. */
NUMKONG_INLINE void nk_each_add_f32_v128_(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result) {
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        v128_t a_f32x4 = wasm_v128_load(a + i);
        v128_t b_f32x4 = wasm_v128_load(b + i);
        wasm_v128_store(result + i, wasm_f32x4_add(a_f32x4, b_f32x4));
    }
    for (; i < n; ++i) result[i] = a[i] + b[i];
}

#pragma endregion F32 Floats
#pragma region BF16 Floats

/** Adds @p n BF16 values of @p a and @p b into @p result, rounding each F32 sum back to BF16. */
NUMKONG_INLINE void nk_each_add_bf16_v128_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result) {
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        nk_b64_vec_t a_bf16_vec, b_bf16_vec;
        nk_load_b64_serial_(a + i, &a_bf16_vec);
        nk_load_b64_serial_(b + i, &b_bf16_vec);
        nk_b128_vec_t a_f32_vec = nk_bf16x4_to_f32x4_v128_(a_bf16_vec);
        nk_b128_vec_t b_f32_vec = nk_bf16x4_to_f32x4_v128_(b_bf16_vec);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_add(a_f32_vec.v128, b_f32_vec.v128);
        nk_b64_vec_t result_bf16_vec = nk_f32x4_to_bf16x4_v128_(result_f32_vec);
        nk_store_b64_serial_(&result_bf16_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        nk_bf16_to_f32_serial_(a + i, &ai);
        nk_bf16_to_f32_serial_(b + i, &bi);
        nk_f32_t sum = ai + bi;
        nk_f32_to_bf16_serial_(&sum, result + i);
    }
}

#pragma endregion BF16 Floats
#pragma region I32 Integers

/** I-BERT-style integer 2ᵗ: takes a Q15 exponent in [−10 × 2¹⁵, 0] and returns round(2ᵗ × 255) as a
 *  U8 weight in each I32 lane; SIMD128 has no per-lane variable shift, so a 4-stage @c bitselect
 *  barrel network keyed on −whole ∈ [0, 10] applies the bias and the shift. */
NUMKONG_INLINE v128_t nk_exp2_u8_i32x4_v128_(v128_t t_q15_i32x4) {
    v128_t const zero_i32x4 = wasm_i32x4_splat(0);
    v128_t const whole_i32x4 = wasm_i32x4_shr(t_q15_i32x4, 15); // arithmetic floor, in [-10,0]
    v128_t const fraction_i32x4 = wasm_v128_and(t_q15_i32x4, wasm_i32x4_splat(0x7FFF));
    v128_t poly_i32x4 = wasm_i32x4_splat(1296); // Q14 Chebyshev coefficients, degree 3
    poly_i32x4 = wasm_i32x4_add(wasm_i32x4_shr(wasm_i32x4_mul(fraction_i32x4, poly_i32x4), 15), wasm_i32x4_splat(3678));
    poly_i32x4 = wasm_i32x4_add(wasm_i32x4_shr(wasm_i32x4_mul(fraction_i32x4, poly_i32x4), 15),
                                wasm_i32x4_splat(11410));
    poly_i32x4 = wasm_i32x4_add(wasm_i32x4_shr(wasm_i32x4_mul(fraction_i32x4, poly_i32x4), 15),
                                wasm_i32x4_splat(16382));
    v128_t const scaled_i32x4 = wasm_i32x4_sub(wasm_i32x4_shl(poly_i32x4, 8), poly_i32x4); // poly · 255
    v128_t const nlz_i32x4 = wasm_i32x4_sub(zero_i32x4, whole_i32x4);                      // -whole, in [0,10]
    v128_t const mask1_i32x4 = wasm_i32x4_ne(wasm_v128_and(nlz_i32x4, wasm_i32x4_splat(1)), zero_i32x4);
    v128_t const mask2_i32x4 = wasm_i32x4_ne(wasm_v128_and(nlz_i32x4, wasm_i32x4_splat(2)), zero_i32x4);
    v128_t const mask4_i32x4 = wasm_i32x4_ne(wasm_v128_and(nlz_i32x4, wasm_i32x4_splat(4)), zero_i32x4);
    v128_t const mask8_i32x4 = wasm_i32x4_ne(wasm_v128_and(nlz_i32x4, wasm_i32x4_splat(8)), zero_i32x4);
    v128_t bias_i32x4 = wasm_i32x4_splat(1 << 13);
    // bias = 1 << (13 + nlz) = (1<<13) << nlz — round-half-up bias, added before the full shift
    bias_i32x4 = wasm_v128_bitselect(wasm_i32x4_shl(bias_i32x4, 1), bias_i32x4, mask1_i32x4);
    bias_i32x4 = wasm_v128_bitselect(wasm_i32x4_shl(bias_i32x4, 2), bias_i32x4, mask2_i32x4);
    bias_i32x4 = wasm_v128_bitselect(wasm_i32x4_shl(bias_i32x4, 4), bias_i32x4, mask4_i32x4);
    bias_i32x4 = wasm_v128_bitselect(wasm_i32x4_shl(bias_i32x4, 8), bias_i32x4, mask8_i32x4);
    v128_t r_i32x4 = wasm_i32x4_shr(wasm_i32x4_add(scaled_i32x4, bias_i32x4), 14);
    // result = (scaled + bias) >> (14 + nlz) = ((scaled+bias) >> 14) >> nlz (exact for non-negatives)
    r_i32x4 = wasm_v128_bitselect(wasm_i32x4_shr(r_i32x4, 1), r_i32x4, mask1_i32x4);
    r_i32x4 = wasm_v128_bitselect(wasm_i32x4_shr(r_i32x4, 2), r_i32x4, mask2_i32x4);
    r_i32x4 = wasm_v128_bitselect(wasm_i32x4_shr(r_i32x4, 4), r_i32x4, mask4_i32x4);
    r_i32x4 = wasm_v128_bitselect(wasm_i32x4_shr(r_i32x4, 8), r_i32x4, mask8_i32x4);
    return r_i32x4; // U8 weight (0..255) per i32 lane
}

#pragma endregion I32 Integers
#pragma region I8 Integers

/** Adds @p n I8 values of @p a and @p b into @p result, saturating. */
NUMKONG_INLINE void nk_each_add_i8_v128_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result) {
    nk_size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        v128_t a_i8x16 = wasm_v128_load(a + i);
        v128_t b_i8x16 = wasm_v128_load(b + i);
        wasm_v128_store(result + i, wasm_i8x16_add_sat(a_i8x16, b_i8x16));
    }
    for (; i < n; ++i) {
        nk_f32_t sum = (nk_f32_t)a[i] + b[i];
        nk_f32_to_i8_serial_(&sum, result + i);
    }
}

#pragma endregion I8 Integers
#pragma region U8 Integers

/** Adds @p n U8 values of @p a and @p b into @p result, saturating. */
NUMKONG_INLINE void nk_each_add_u8_v128_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result) {
    nk_size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        v128_t a_u8x16 = wasm_v128_load(a + i);
        v128_t b_u8x16 = wasm_v128_load(b + i);
        wasm_v128_store(result + i, wasm_u8x16_add_sat(a_u8x16, b_u8x16));
    }
    for (; i < n; ++i) {
        nk_f32_t sum = (nk_f32_t)a[i] + b[i];
        nk_f32_to_u8_serial_(&sum, result + i);
    }
}

#pragma endregion U8 Integers

#if NUMKONG_TARGET_V128
#if NUMKONG_FAMILY_EACH
NUMKONG_API nk_status_t nk_each_sum_f32_v128(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f32_t *result,
                                             nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_f32_v128_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_bf16_v128(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_bf16_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_bf16_v128_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_i8_v128(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_i8_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_i8_v128_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_sum_u8_v128(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u8_t *result,
                                            nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_u8_v128_(a, b, n, result);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_EACH
#endif // NUMKONG_TARGET_V128

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_EACH_V128_H
