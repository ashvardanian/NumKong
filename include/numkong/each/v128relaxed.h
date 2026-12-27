/**
 *  @file include/numkong/each/v128relaxed.h
 *  @author Ash Vardanian
 *  @date April 3, 2026
 *  @brief SIMD-accelerated elementwise arithmetic for WASM.
 *
 *  @sa c/numkong/each.h
 *
 *  Provides WASM relaxed-SIMD implementations of elementwise operations:
 *  - Sum: result[i] = a[i] + b[i], for f16 only; the other dtypes live in <tt>each/v128.h</tt>
 *  - Scale: result[i] = α · a[i] + β
 *  - Blend: result[i] = α · a[i] + β · b[i]
 *  - FMA: result[i] = α · a[i] · b[i] + β · c[i]
 *
 *  For dtypes: f32, f16, bf16, i8, u8
 */
#ifndef NUMKONG_EACH_V128RELAXED_H
#define NUMKONG_EACH_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include "numkong/types.h"            // `nk_f32_t`
#include "numkong/each/v128.h"        // `nk_each_add_f32_v128_`
#include "numkong/cast/serial.h"      // `nk_load_b64_serial_`
#include "numkong/cast/v128.h"        // `nk_bf16x4_to_f32x4_v128_`
#include "numkong/cast/v128relaxed.h" // `nk_f16x4_to_f32x4_v128relaxed_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

#pragma region F32 Floats

/** Splits 2ˣ into a degree-7 polynomial mantissa in [2^−½, 2^½] and @p whole_i32x4 = round(x), for
 *  x clamped to ±100000, as @c nk_f32_exp2_split_serial_: −∞ gives a zero mantissa, and +∞ and NaN
 *  return themselves, all with a zero exponent. */
NUMKONG_INLINE v128_t nk_exp2_split_f32x4_v128relaxed_(v128_t input_f32x4, v128_t *whole_i32x4) {
    v128_t const x_f32x4 = wasm_f32x4_max(wasm_f32x4_min(input_f32x4, wasm_f32x4_splat(100000.0f)),
                                          wasm_f32x4_splat(-100000.0f));
    v128_t const whole_f32x4 = wasm_f32x4_nearest(x_f32x4);
    v128_t const reduced_f32x4 = wasm_f32x4_sub(x_f32x4, whole_f32x4);
    v128_t poly_f32x4 = wasm_f32x4_splat(1.52527338e-5f);
    poly_f32x4 = wasm_f32x4_relaxed_madd(poly_f32x4, reduced_f32x4, wasm_f32x4_splat(1.54035304e-4f));
    poly_f32x4 = wasm_f32x4_relaxed_madd(poly_f32x4, reduced_f32x4, wasm_f32x4_splat(1.33335581e-3f));
    poly_f32x4 = wasm_f32x4_relaxed_madd(poly_f32x4, reduced_f32x4, wasm_f32x4_splat(9.61812910e-3f));
    poly_f32x4 = wasm_f32x4_relaxed_madd(poly_f32x4, reduced_f32x4, wasm_f32x4_splat(5.55041087e-2f));
    poly_f32x4 = wasm_f32x4_relaxed_madd(poly_f32x4, reduced_f32x4, wasm_f32x4_splat(2.40226507e-1f));
    poly_f32x4 = wasm_f32x4_relaxed_madd(poly_f32x4, reduced_f32x4, wasm_f32x4_splat(6.93147181e-1f));
    poly_f32x4 = wasm_f32x4_relaxed_madd(poly_f32x4, reduced_f32x4, wasm_f32x4_splat(1.0f));
    v128_t const finite_f32x4 = wasm_f32x4_lt(wasm_f32x4_abs(input_f32x4), wasm_f32x4_splat(NUMKONG_F32_INF));
    v128_t const edge_f32x4 = wasm_v128_andnot(input_f32x4,
                                               wasm_f32x4_eq(input_f32x4, wasm_f32x4_splat(-NUMKONG_F32_INF)));
    *whole_i32x4 = wasm_v128_and(wasm_i32x4_trunc_sat_f32x4(whole_f32x4), finite_f32x4);
    return wasm_v128_bitselect(poly_f32x4, edge_f32x4, finite_f32x4);
}

/** Vectorized 2ˣ (Relaxed SIMD), as @c nk_f32_exp2_serial_: NaN stays NaN, 128 and up give +∞, −150
 *  and down give 0, and the rest reconstruct directly from @c nk_exp2_split_f32x4_v128relaxed_ :
 *  its first power joins the polynomial's exponent field, and the second rounds once. */
NUMKONG_INLINE v128_t nk_exp2_f32x4_v128relaxed_(v128_t input_f32x4) {
    v128_t whole_i32x4;
    v128_t const poly_f32x4 = nk_exp2_split_f32x4_v128relaxed_(input_f32x4, &whole_i32x4);
    v128_t const clamped_i32x4 = wasm_i32x4_max(wasm_i32x4_min(whole_i32x4, wasm_i32x4_splat(129)),
                                                wasm_i32x4_splat(-152));
    v128_t const half_i32x4 = wasm_i32x4_shr(clamped_i32x4, 1);
    v128_t const low_f32x4 = wasm_i32x4_add(poly_f32x4, wasm_i32x4_shl(half_i32x4, 23));
    v128_t const high_f32x4 = wasm_i32x4_shl(
        wasm_i32x4_add(wasm_i32x4_sub(clamped_i32x4, half_i32x4), wasm_i32x4_splat(127)), 23);
    v128_t const value_f32x4 = wasm_f32x4_mul(low_f32x4, high_f32x4);
    v128_t const capped_f32x4 = wasm_v128_bitselect(wasm_f32x4_splat(NUMKONG_F32_INF), value_f32x4,
                                                    wasm_f32x4_ge(input_f32x4, wasm_f32x4_splat(128.0f)));
    return wasm_v128_andnot(capped_f32x4, wasm_f32x4_le(input_f32x4, wasm_f32x4_splat(-150.0f)));
}

/** Maps @p n F32 values of @p a to @p alpha_val × a + @p beta_val in @p result. */
NUMKONG_INLINE void nk_each_affine_f32_v128relaxed_(nk_f32_t const *a, nk_size_t n, nk_f32_t alpha_val,
                                                    nk_f32_t beta_val, nk_f32_t *result) {
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        v128_t a_f32x4 = wasm_v128_load(a + i);
        wasm_v128_store(result + i, wasm_f32x4_relaxed_madd(a_f32x4, alpha_f32x4, beta_f32x4));
    }
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val;
}

#pragma endregion F32 Floats

#pragma region F16 Floats

/** Widens up to 4 F16 values into F32 lanes, leaving zeros past them. */
NUMKONG_INLINE v128_t nk_each_partial_f32x4_v128relaxed_(nk_f16_t const *values, nk_size_t count) {
    nk_b64_vec_t bits_vec;
    nk_partial_load_b16x4_serial_(values, &bits_vec, count);
    return nk_f16x4_to_f32x4_v128relaxed_(bits_vec).v128;
}

/** Narrows F32 lanes and writes the first @p count of 4 values. */
NUMKONG_INLINE void nk_partial_store_f32x4_to_f16x4_v128relaxed_(nk_b128_vec_t values_vec, nk_f16_t *destination,
                                                                 nk_size_t count) {
    nk_b64_vec_t bits_vec = nk_f32x4_to_f16x4_v128relaxed_(values_vec);
    nk_partial_store_b16x4_serial_(&bits_vec, destination, count);
}

/** Adds @p n F16 values of @p a and @p b into @p result, rounding each F32 sum back to F16. */
NUMKONG_INLINE void nk_each_add_f16_v128relaxed_(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result) {
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        nk_b64_vec_t a_f16_vec, b_f16_vec;
        nk_load_b64_serial_(a + i, &a_f16_vec);
        nk_load_b64_serial_(b + i, &b_f16_vec);
        nk_b128_vec_t a_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(a_f16_vec);
        nk_b128_vec_t b_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(b_f16_vec);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_add(a_f32_vec.v128, b_f32_vec.v128);
        nk_b64_vec_t result_f16_vec = nk_f32x4_to_f16x4_v128relaxed_(result_f32_vec);
        nk_store_b64_serial_(&result_f16_vec, result + i);
    }
    if (i < n) {
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_add(nk_each_partial_f32x4_v128relaxed_(a + i, n - i),
                                             nk_each_partial_f32x4_v128relaxed_(b + i, n - i));
        nk_partial_store_f32x4_to_f16x4_v128relaxed_(result_f32_vec, result + i, n - i);
    }
}

/** Maps @p n F16 values of @p a to @p alpha_val × a + @p beta_val in F32, rounded back to F16. */
NUMKONG_INLINE void nk_each_affine_f16_v128relaxed_(nk_f16_t const *a, nk_size_t n, nk_f32_t alpha_val,
                                                    nk_f32_t beta_val, nk_f16_t *result) {
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;

    for (; i + 4 <= n; i += 4) {
        nk_b64_vec_t a_f16_vec;
        nk_load_b64_serial_(a + i, &a_f16_vec);
        nk_b128_vec_t a_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(a_f16_vec);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, alpha_f32x4, beta_f32x4);
        nk_b64_vec_t result_f16_vec = nk_f32x4_to_f16x4_v128relaxed_(result_f32_vec);
        nk_store_b64_serial_(&result_f16_vec, result + i);
    }
    if (i < n) {
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(nk_each_partial_f32x4_v128relaxed_(a + i, n - i), alpha_f32x4,
                                                      beta_f32x4);
        nk_partial_store_f32x4_to_f16x4_v128relaxed_(result_f32_vec, result + i, n - i);
    }
}

#pragma endregion F16 Floats

#pragma region BF16 Floats

/** Maps @p n BF16 values of @p a to @p alpha_val × a + @p beta_val in F32, rounded back to BF16. */
NUMKONG_INLINE void nk_each_affine_bf16_v128relaxed_(nk_bf16_t const *a, nk_size_t n, nk_f32_t alpha_val,
                                                     nk_f32_t beta_val, nk_bf16_t *result) {
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;

    for (; i + 4 <= n; i += 4) {
        nk_b64_vec_t a_bf16_vec;
        nk_load_b64_serial_(a + i, &a_bf16_vec);
        nk_b128_vec_t a_f32_vec = nk_bf16x4_to_f32x4_v128_(a_bf16_vec);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, alpha_f32x4, beta_f32x4);
        nk_b64_vec_t result_bf16_vec = nk_f32x4_to_bf16x4_v128_(result_f32_vec);
        nk_store_b64_serial_(&result_bf16_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t ai;
        nk_bf16_to_f32_serial_(a + i, &ai);
        nk_f32_t sum = alpha_val * ai + beta_val;
        nk_f32_to_bf16_serial_(&sum, result + i);
    }
}

#pragma endregion BF16 Floats

#pragma region I8 Integers

/** Maps @p n I8 values of @p a to @p alpha_val × a + @p beta_val in F32, rounded and saturated. */
NUMKONG_INLINE void nk_each_affine_i8_v128relaxed_(nk_i8_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                                   nk_i8_t *result) {
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;

    for (; i + 4 <= n; i += 4) {
        nk_b32_vec_t a_i8_vec;
        nk_load_b32_serial_(a + i, &a_i8_vec);
        nk_b128_vec_t a_f32_vec = nk_i8x4_to_f32x4_v128_(a_i8_vec);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, alpha_f32x4, beta_f32x4);
        nk_b32_vec_t result_i8_vec = nk_f32x4_to_i8x4_v128_(result_f32_vec);
        nk_store_b32_serial_(&result_i8_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t sum = alpha_val * a[i] + beta_val;
        nk_f32_to_i8_serial_(&sum, result + i);
    }
}

#pragma endregion I8 Integers

#pragma region U8 Integers

/** Maps @p n U8 values of @p a to @p alpha_val × a + @p beta_val in F32, rounded and saturated. */
NUMKONG_INLINE void nk_each_affine_u8_v128relaxed_(nk_u8_t const *a, nk_size_t n, nk_f32_t alpha_val, nk_f32_t beta_val,
                                                   nk_u8_t *result) {
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;

    for (; i + 4 <= n; i += 4) {
        nk_b32_vec_t a_u8_vec;
        nk_load_b32_serial_(a + i, &a_u8_vec);
        nk_b128_vec_t a_f32_vec = nk_u8x4_to_f32x4_v128_(a_u8_vec);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(a_f32_vec.v128, alpha_f32x4, beta_f32x4);
        nk_b32_vec_t result_u8_vec = nk_f32x4_to_u8x4_v128_(result_f32_vec);
        nk_store_b32_serial_(&result_u8_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t sum = alpha_val * a[i] + beta_val;
        nk_f32_to_u8_serial_(&sum, result + i);
    }
}

#pragma endregion U8 Integers

#if NUMKONG_TARGET_V128RELAXED
#if NUMKONG_FAMILY_EACH

#pragma region F32 Floats

NUMKONG_API nk_status_t nk_each_scale_f32_v128relaxed(nk_f32_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                      nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_f32_v128relaxed_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f32_v128relaxed(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                      nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_f32_v128_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_f32_v128relaxed_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_f32_v128relaxed_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        v128_t a_f32x4 = wasm_v128_load(a + i);
        v128_t b_f32x4 = wasm_v128_load(b + i);
        v128_t a_scaled_f32x4 = wasm_f32x4_mul(a_f32x4, alpha_f32x4);
        wasm_v128_store(result + i, wasm_f32x4_relaxed_madd(b_f32x4, beta_f32x4, a_scaled_f32x4));
    }
    for (; i < n; ++i) result[i] = alpha_val * a[i] + beta_val * b[i];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f32_v128relaxed(         //
    nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        v128_t a_f32x4 = wasm_v128_load(a + i);
        v128_t b_f32x4 = wasm_v128_load(b + i);
        v128_t c_f32x4 = wasm_v128_load(c + i);
        v128_t ab_f32x4 = wasm_f32x4_mul(a_f32x4, b_f32x4);
        v128_t ab_scaled_f32x4 = wasm_f32x4_mul(ab_f32x4, alpha_f32x4);
        wasm_v128_store(result + i, wasm_f32x4_relaxed_madd(c_f32x4, beta_f32x4, ab_scaled_f32x4));
    }
    for (; i < n; ++i) result[i] = alpha_val * a[i] * b[i] + beta_val * c[i];
    return nk_success_k;
}

#pragma endregion F32 Floats

#pragma region F16 Floats

NUMKONG_API nk_status_t nk_each_sum_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f16_t *result,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_add_f16_v128relaxed_(a, b, n, result);

    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_scale_f16_v128relaxed(nk_f16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                      nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_f16_v128relaxed_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_f16_v128relaxed(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                      nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_f16_v128relaxed_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_f16_v128relaxed_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_f16_v128relaxed_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        nk_b64_vec_t a_f16_vec, b_f16_vec;
        nk_load_b64_serial_(a + i, &a_f16_vec);
        nk_load_b64_serial_(b + i, &b_f16_vec);
        nk_b128_vec_t a_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(a_f16_vec);
        nk_b128_vec_t b_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(b_f16_vec);
        v128_t a_scaled_f32x4 = wasm_f32x4_mul(a_f32_vec.v128, alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, beta_f32x4, a_scaled_f32x4);
        nk_b64_vec_t result_f16_vec = nk_f32x4_to_f16x4_v128relaxed_(result_f32_vec);
        nk_store_b64_serial_(&result_f16_vec, result + i);
    }
    if (i < n) {
        v128_t a_scaled_f32x4 = wasm_f32x4_mul(nk_each_partial_f32x4_v128relaxed_(a + i, n - i), alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(nk_each_partial_f32x4_v128relaxed_(b + i, n - i), beta_f32x4,
                                                      a_scaled_f32x4);
        nk_partial_store_f32x4_to_f16x4_v128relaxed_(result_f32_vec, result + i, n - i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_f16_v128relaxed(         //
    nk_f16_t const *a, nk_f16_t const *b, nk_f16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_f16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;

    for (; i + 4 <= n; i += 4) {
        nk_b64_vec_t a_f16_vec, b_f16_vec, c_f16_vec;
        nk_load_b64_serial_(a + i, &a_f16_vec);
        nk_load_b64_serial_(b + i, &b_f16_vec);
        nk_load_b64_serial_(c + i, &c_f16_vec);
        nk_b128_vec_t a_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(a_f16_vec);
        nk_b128_vec_t b_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(b_f16_vec);
        nk_b128_vec_t c_f32_vec = nk_f16x4_to_f32x4_v128relaxed_(c_f16_vec);
        v128_t ab_f32x4 = wasm_f32x4_mul(a_f32_vec.v128, b_f32_vec.v128);
        v128_t ab_scaled_f32x4 = wasm_f32x4_mul(ab_f32x4, alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(c_f32_vec.v128, beta_f32x4, ab_scaled_f32x4);
        nk_b64_vec_t result_f16_vec = nk_f32x4_to_f16x4_v128relaxed_(result_f32_vec);
        nk_store_b64_serial_(&result_f16_vec, result + i);
    }
    if (i < n) {
        v128_t ab_f32x4 = wasm_f32x4_mul(nk_each_partial_f32x4_v128relaxed_(a + i, n - i),
                                         nk_each_partial_f32x4_v128relaxed_(b + i, n - i));
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(nk_each_partial_f32x4_v128relaxed_(c + i, n - i), beta_f32x4,
                                                      wasm_f32x4_mul(ab_f32x4, alpha_f32x4));
        nk_partial_store_f32x4_to_f16x4_v128relaxed_(result_f32_vec, result + i, n - i);
    }
    return nk_success_k;
}

#pragma endregion F16 Floats

#pragma region BF16 Floats

NUMKONG_API nk_status_t nk_each_scale_bf16_v128relaxed(nk_bf16_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                       nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_bf16_v128relaxed_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_bf16_v128relaxed(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                       nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_bf16_v128_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_bf16_v128relaxed_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_bf16_v128relaxed_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        nk_b64_vec_t a_bf16_vec, b_bf16_vec;
        nk_load_b64_serial_(a + i, &a_bf16_vec);
        nk_load_b64_serial_(b + i, &b_bf16_vec);
        nk_b128_vec_t a_f32_vec = nk_bf16x4_to_f32x4_v128_(a_bf16_vec);
        nk_b128_vec_t b_f32_vec = nk_bf16x4_to_f32x4_v128_(b_bf16_vec);
        v128_t a_scaled_f32x4 = wasm_f32x4_mul(a_f32_vec.v128, alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, beta_f32x4, a_scaled_f32x4);
        nk_b64_vec_t result_bf16_vec = nk_f32x4_to_bf16x4_v128_(result_f32_vec);
        nk_store_b64_serial_(&result_bf16_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t ai, bi;
        nk_bf16_to_f32_serial_(a + i, &ai);
        nk_bf16_to_f32_serial_(b + i, &bi);
        nk_f32_t sum = alpha_val * ai + beta_val * bi;
        nk_f32_to_bf16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_bf16_v128relaxed(           //
    nk_bf16_t const *a, nk_bf16_t const *b, nk_bf16_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_bf16_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;

    for (; i + 4 <= n; i += 4) {
        nk_b64_vec_t a_bf16_vec, b_bf16_vec, c_bf16_vec;
        nk_load_b64_serial_(a + i, &a_bf16_vec);
        nk_load_b64_serial_(b + i, &b_bf16_vec);
        nk_load_b64_serial_(c + i, &c_bf16_vec);
        nk_b128_vec_t a_f32_vec = nk_bf16x4_to_f32x4_v128_(a_bf16_vec);
        nk_b128_vec_t b_f32_vec = nk_bf16x4_to_f32x4_v128_(b_bf16_vec);
        nk_b128_vec_t c_f32_vec = nk_bf16x4_to_f32x4_v128_(c_bf16_vec);
        v128_t ab_f32x4 = wasm_f32x4_mul(a_f32_vec.v128, b_f32_vec.v128);
        v128_t ab_scaled_f32x4 = wasm_f32x4_mul(ab_f32x4, alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(c_f32_vec.v128, beta_f32x4, ab_scaled_f32x4);
        nk_b64_vec_t result_bf16_vec = nk_f32x4_to_bf16x4_v128_(result_f32_vec);
        nk_store_b64_serial_(&result_bf16_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t ai, bi, ci;
        nk_bf16_to_f32_serial_(a + i, &ai);
        nk_bf16_to_f32_serial_(b + i, &bi);
        nk_bf16_to_f32_serial_(c + i, &ci);
        nk_f32_t sum = alpha_val * ai * bi + beta_val * ci;
        nk_f32_to_bf16_serial_(&sum, result + i);
    }
    return nk_success_k;
}

#pragma endregion BF16 Floats

#pragma region I8 Integers

NUMKONG_API nk_status_t nk_each_scale_i8_v128relaxed(nk_i8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                     nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_i8_v128relaxed_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_i8_v128relaxed(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n,
                                                     nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_i8_v128_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_i8_v128relaxed_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_i8_v128relaxed_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        nk_b32_vec_t a_i8_vec, b_i8_vec;
        nk_load_b32_serial_(a + i, &a_i8_vec);
        nk_load_b32_serial_(b + i, &b_i8_vec);
        nk_b128_vec_t a_f32_vec = nk_i8x4_to_f32x4_v128_(a_i8_vec);
        nk_b128_vec_t b_f32_vec = nk_i8x4_to_f32x4_v128_(b_i8_vec);
        v128_t a_scaled_f32x4 = wasm_f32x4_mul(a_f32_vec.v128, alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, beta_f32x4, a_scaled_f32x4);
        nk_b32_vec_t result_i8_vec = nk_f32x4_to_i8x4_v128_(result_f32_vec);
        nk_store_b32_serial_(&result_i8_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t sum = alpha_val * a[i] + beta_val * b[i];
        nk_f32_to_i8_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_i8_v128relaxed(       //
    nk_i8_t const *a, nk_i8_t const *b, nk_i8_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_i8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;

    for (; i + 4 <= n; i += 4) {
        nk_b32_vec_t a_i8_vec, b_i8_vec, c_i8_vec;
        nk_load_b32_serial_(a + i, &a_i8_vec);
        nk_load_b32_serial_(b + i, &b_i8_vec);
        nk_load_b32_serial_(c + i, &c_i8_vec);
        nk_b128_vec_t a_f32_vec = nk_i8x4_to_f32x4_v128_(a_i8_vec);
        nk_b128_vec_t b_f32_vec = nk_i8x4_to_f32x4_v128_(b_i8_vec);
        nk_b128_vec_t c_f32_vec = nk_i8x4_to_f32x4_v128_(c_i8_vec);
        v128_t ab_f32x4 = wasm_f32x4_mul(a_f32_vec.v128, b_f32_vec.v128);
        v128_t ab_scaled_f32x4 = wasm_f32x4_mul(ab_f32x4, alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(c_f32_vec.v128, beta_f32x4, ab_scaled_f32x4);
        nk_b32_vec_t result_i8_vec = nk_f32x4_to_i8x4_v128_(result_f32_vec);
        nk_store_b32_serial_(&result_i8_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t sum = alpha_val * a[i] * b[i] + beta_val * c[i];
        nk_f32_to_i8_serial_(&sum, result + i);
    }
    return nk_success_k;
}

#pragma endregion I8 Integers

#pragma region U8 Integers

NUMKONG_API nk_status_t nk_each_scale_u8_v128relaxed(nk_u8_t const *a, nk_size_t n, nk_f32_t const *alpha,
                                                     nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_each_affine_u8_v128relaxed_(a, n, *alpha, *beta, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_blend_u8_v128relaxed(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n,
                                                     nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    if (alpha_val == 1 && beta_val == 1) {
        nk_each_add_u8_v128_(a, b, n, result);
        return nk_success_k;
    }
    else if (alpha_val == 0 || beta_val == 0) {
        if (beta_val == 0) { nk_each_affine_u8_v128relaxed_(a, n, alpha_val, 0, result); }
        else { nk_each_affine_u8_v128relaxed_(b, n, beta_val, 0, result); }
        return nk_success_k;
    }
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        nk_b32_vec_t a_u8_vec, b_u8_vec;
        nk_load_b32_serial_(a + i, &a_u8_vec);
        nk_load_b32_serial_(b + i, &b_u8_vec);
        nk_b128_vec_t a_f32_vec = nk_u8x4_to_f32x4_v128_(a_u8_vec);
        nk_b128_vec_t b_f32_vec = nk_u8x4_to_f32x4_v128_(b_u8_vec);
        v128_t a_scaled_f32x4 = wasm_f32x4_mul(a_f32_vec.v128, alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(b_f32_vec.v128, beta_f32x4, a_scaled_f32x4);
        nk_b32_vec_t result_u8_vec = nk_f32x4_to_u8x4_v128_(result_f32_vec);
        nk_store_b32_serial_(&result_u8_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t sum = alpha_val * a[i] + beta_val * b[i];
        nk_f32_to_u8_serial_(&sum, result + i);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_each_fma_u8_v128relaxed(       //
    nk_u8_t const *a, nk_u8_t const *b, nk_u8_t const *c, //
    nk_size_t n, nk_f32_t const *alpha, nk_f32_t const *beta, nk_u8_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t alpha_val = *alpha;
    nk_f32_t beta_val = *beta;
    v128_t alpha_f32x4 = wasm_f32x4_splat(alpha_val);
    v128_t beta_f32x4 = wasm_f32x4_splat(beta_val);
    nk_size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        nk_b32_vec_t a_u8_vec, b_u8_vec, c_u8_vec;
        nk_load_b32_serial_(a + i, &a_u8_vec);
        nk_load_b32_serial_(b + i, &b_u8_vec);
        nk_load_b32_serial_(c + i, &c_u8_vec);
        nk_b128_vec_t a_f32_vec = nk_u8x4_to_f32x4_v128_(a_u8_vec);
        nk_b128_vec_t b_f32_vec = nk_u8x4_to_f32x4_v128_(b_u8_vec);
        nk_b128_vec_t c_f32_vec = nk_u8x4_to_f32x4_v128_(c_u8_vec);
        v128_t ab_f32x4 = wasm_f32x4_mul(a_f32_vec.v128, b_f32_vec.v128);
        v128_t ab_scaled_f32x4 = wasm_f32x4_mul(ab_f32x4, alpha_f32x4);
        nk_b128_vec_t result_f32_vec;
        result_f32_vec.v128 = wasm_f32x4_relaxed_madd(c_f32_vec.v128, beta_f32x4, ab_scaled_f32x4);
        nk_b32_vec_t result_u8_vec = nk_f32x4_to_u8x4_v128_(result_f32_vec);
        nk_store_b32_serial_(&result_u8_vec, result + i);
    }
    for (; i < n; ++i) {
        nk_f32_t sum = alpha_val * a[i] * b[i] + beta_val * c[i];
        nk_f32_to_u8_serial_(&sum, result + i);
    }
    return nk_success_k;
}

#pragma endregion U8 Integers

#endif // NUMKONG_FAMILY_EACH
#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_

#endif // NUMKONG_EACH_V128RELAXED_H
