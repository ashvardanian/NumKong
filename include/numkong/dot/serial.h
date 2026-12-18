/**
 *  @file include/numkong/dot/serial.h
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief SWAR-accelerated dot products for SIMD-free CPUs.
 *
 *  @sa c/numkong/dot.h
 *
 *  @section dot_serial_instructions Serial Fallback Implementation
 *
 *  The serial backend provides portable scalar implementations for all numeric types without any
 *  SIMD extensions. While significantly slower than vectorized implementations, these serve as:
 *
 *  - Reference implementations for correctness validation
 *  - Fallbacks for platforms without SIMD support (WASM, older CPUs)
 *  - Baseline for benchmarking vectorized speedups
 *
 *  For f64 dot products, compensated Kahan-style summation minimizes floating-point accumulation
 *  errors. For smaller types — f16, bf16, and FP8 — values upcast to f32 for accumulation.
 *
 *  @section dot_serial_stateful Stateful Streaming Logic
 *
 *  To build memory-optimal tiled algorithms, this file defines following structures and
 *  force-inlined @c NUMKONG_INLINE functions:
 *
 *  - nk_dot_f64x2 state with compensated summation for numerical stability,
 *  - nk_dot_f32x4 state with simple f32 accumulation,
 *  - nk_dot_f16x8 state for f16 inputs via f32 upcasting,
 *  - nk_dot_bf16x8 state for bf16 inputs via f32 upcasting,
 *  - nk_dot_i8x16 for 8-bit signed integer inputs,
 *  - nk_dot_u8x16 for 8-bit unsigned integer inputs,
 *  - nk_dot_e4m3x16, nk_dot_e5m2x16, nk_dot_e2m3x16, nk_dot_e3m2x16 for FP8/FP6 inputs,
 *  - nk_dot_e2m1x16 for FP4 inputs,
 *  - nk_dot_i4x16, nk_dot_u4x16 for 4-bit integer inputs.
 *
 *  @code{.c}
 *  nk_dot_f64x2_state_serial_t state_first, state_second, state_third, state_fourth;
 *  nk_b128_vec_t query_f64x2, target_first_f64x2, target_second_f64x2, target_third_f64x2, target_fourth_f64x2;
 *  nk_dot_f64x2_init_serial(&state_first);
 *  nk_dot_f64x2_init_serial(&state_second);
 *  nk_dot_f64x2_init_serial(&state_third);
 *  nk_dot_f64x2_init_serial(&state_fourth);
 *  for (nk_size_t index = 0; index + 2 <= depth; index += 2) {
 *      query_f64x2.f64s[0] = query_ptr[index], query_f64x2.f64s[1] = query_ptr[index + 1];
 *      target_first_f64x2.f64s[0] = target_first_ptr[index];
 *      target_first_f64x2.f64s[1] = target_first_ptr[index + 1];
 *      target_second_f64x2.f64s[0] = target_second_ptr[index];
 *      target_second_f64x2.f64s[1] = target_second_ptr[index + 1];
 *      target_third_f64x2.f64s[0] = target_third_ptr[index];
 *      target_third_f64x2.f64s[1] = target_third_ptr[index + 1];
 *      target_fourth_f64x2.f64s[0] = target_fourth_ptr[index];
 *      target_fourth_f64x2.f64s[1] = target_fourth_ptr[index + 1];
 *      nk_dot_f64x2_update_serial(&state_first, query_f64x2, target_first_f64x2, index, 2);
 *      nk_dot_f64x2_update_serial(&state_second, query_f64x2, target_second_f64x2, index, 2);
 *      nk_dot_f64x2_update_serial(&state_third, query_f64x2, target_third_f64x2, index, 2);
 *      nk_dot_f64x2_update_serial(&state_fourth, query_f64x2, target_fourth_f64x2, index, 2);
 *  }
 *  nk_b256_vec_t results_f64x4;
 *  nk_dot_f64x2_finalize_serial(&state_first, &state_second, &state_third, &state_fourth, depth, &results_f64x4);
 *  @endcode
 *
 *  Integer types follow a similar pattern with appropriate type changes:
 *
 *  @code{.c}
 *  nk_dot_i8x16_state_serial_t state_first, state_second, state_third, state_fourth;
 *  nk_b128_vec_t query_i8x16, target_first_i8x16, target_second_i8x16, target_third_i8x16, target_fourth_i8x16;
 *  nk_dot_i8x16_init_serial(&state_first);
 *  nk_dot_i8x16_init_serial(&state_second);
 *  nk_dot_i8x16_init_serial(&state_third);
 *  nk_dot_i8x16_init_serial(&state_fourth);
 *  for (nk_size_t index = 0; index + 16 <= depth; index += 16) {
 *      memcpy(query_i8x16.i8s, query_ptr + index, 16);
 *      memcpy(target_first_i8x16.i8s, target_first_ptr + index, 16);
 *      memcpy(target_second_i8x16.i8s, target_second_ptr + index, 16);
 *      memcpy(target_third_i8x16.i8s, target_third_ptr + index, 16);
 *      memcpy(target_fourth_i8x16.i8s, target_fourth_ptr + index, 16);
 *      nk_dot_i8x16_update_serial(&state_first, query_i8x16, target_first_i8x16, index, 16);
 *      nk_dot_i8x16_update_serial(&state_second, query_i8x16, target_second_i8x16, index, 16);
 *      nk_dot_i8x16_update_serial(&state_third, query_i8x16, target_third_i8x16, index, 16);
 *      nk_dot_i8x16_update_serial(&state_fourth, query_i8x16, target_fourth_i8x16, index, 16);
 *  }
 *  nk_b128_vec_t results_i32x4;
 *  nk_dot_i8x16_finalize_serial(&state_first, &state_second, &state_third, &state_fourth, depth, &results_i32x4);
 *  @endcode
 */
#ifndef NUMKONG_DOT_SERIAL_H
#define NUMKONG_DOT_SERIAL_H

#include "numkong/types.h"         // `nk_u8_t`
#include "numkong/reduce/serial.h" // `nk_f64_abs_`

#if defined(__cplusplus)
extern "C" {
#endif

/** Generates @c nk_dot_<input_type>_, a dot product with simple accumulation. */
#define nk_define_dot_(input_type, accumulator_type, output_type, load_and_convert)                               \
    NUMKONG_INLINE void nk_dot_##input_type##_serial_(nk_##input_type##_t const *a, nk_##input_type##_t const *b, \
                                                      nk_size_t n, nk_##output_type##_t *result) {                \
        nk_##accumulator_type##_t sum = 0, a_value, b_value;                                                      \
        for (nk_size_t i = 0; i != n; ++i) {                                                                      \
            load_and_convert(a + i, &a_value);                                                                    \
            load_and_convert(b + i, &b_value);                                                                    \
            sum += a_value * b_value;                                                                             \
        }                                                                                                         \
        *result = (nk_##output_type##_t)sum;                                                                      \
    }

/** Generates @c nk_dot_<input_type>_, a complex dot product with simple accumulation. */
#define nk_define_dot_complex_(input_type, accumulator_type, output_complex_type, load_and_convert)              \
    NUMKONG_INLINE void nk_dot_##input_type##_serial_(nk_##input_type##_t const *a_pairs,                        \
                                                      nk_##input_type##_t const *b_pairs, nk_size_t count_pairs, \
                                                      nk_##output_complex_type##_t *result) {                    \
        nk_##accumulator_type##_t sum_real = 0, sum_imag = 0;                                                    \
        nk_##accumulator_type##_t a_real, b_real, a_imag, b_imag;                                                \
        for (nk_size_t i = 0; i != count_pairs; ++i) {                                                           \
            load_and_convert(&(a_pairs + i)->real, &a_real);                                                     \
            load_and_convert(&(b_pairs + i)->real, &b_real);                                                     \
            load_and_convert(&(a_pairs + i)->imag, &a_imag);                                                     \
            load_and_convert(&(b_pairs + i)->imag, &b_imag);                                                     \
            sum_real += a_real * b_real - a_imag * b_imag;                                                       \
            sum_imag += a_real * b_imag + a_imag * b_real;                                                       \
        }                                                                                                        \
        result->real = sum_real;                                                                                 \
        result->imag = sum_imag;                                                                                 \
    }

/** Generates @c nk_vdot_<input_type>_, a conjugated complex dot product, simply accumulated. */
#define nk_define_vdot_complex_(input_type, accumulator_type, output_complex_type, load_and_convert)              \
    NUMKONG_INLINE void nk_vdot_##input_type##_serial_(nk_##input_type##_t const *a_pairs,                        \
                                                       nk_##input_type##_t const *b_pairs, nk_size_t count_pairs, \
                                                       nk_##output_complex_type##_t *result) {                    \
        nk_##accumulator_type##_t sum_real = 0, sum_imag = 0;                                                     \
        nk_##accumulator_type##_t a_real, b_real, a_imag, b_imag;                                                 \
        for (nk_size_t i = 0; i != count_pairs; ++i) {                                                            \
            load_and_convert(&(a_pairs + i)->real, &a_real);                                                      \
            load_and_convert(&(b_pairs + i)->real, &b_real);                                                      \
            load_and_convert(&(a_pairs + i)->imag, &a_imag);                                                      \
            load_and_convert(&(b_pairs + i)->imag, &b_imag);                                                      \
            sum_real += a_real * b_real + a_imag * b_imag;                                                        \
            sum_imag += a_real * b_imag - a_imag * b_real;                                                        \
        }                                                                                                         \
        result->real = sum_real;                                                                                  \
        result->imag = sum_imag;                                                                                  \
    }

/** Generates @c nk_<api_name>_<input_type>_serial, the public kernel over its helper. */
#define nk_define_dot_serial_(api_name, input_type, output_type)                                                      \
    NUMKONG_API nk_status_t nk_##api_name##_##input_type##_serial(nk_##input_type##_t const *a,                       \
                                                                  nk_##input_type##_t const *b, nk_size_t n,          \
                                                                  nk_##output_type##_t *result, nk_stream_t stream) { \
        if (stream) return nk_device_memory_mismatch_k;                                                               \
        nk_##api_name##_##input_type##_serial_(a, b, n, result);                                                      \
        return nk_success_k;                                                                                          \
    }

/*  GCC inlines a helper only into callers whose targets include its own, so serial code builds at
 *  the Armv8-A floor. */
#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

nk_define_dot_(f32, f64, f64, nk_assign_from_to_)                 // nk_dot_f32_serial_
nk_define_dot_complex_(f32c, f64, f64c, nk_assign_from_to_)       // nk_dot_f32c_serial_
nk_define_vdot_complex_(f32c, f64, f64c, nk_assign_from_to_)      // nk_vdot_f32c_serial_
nk_define_dot_(f16, f32, f32, nk_f16_to_f32_serial_)              // nk_dot_f16_serial_
nk_define_dot_complex_(f16c, f32, f32c, nk_f16_to_f32_serial_)    // nk_dot_f16c_serial_
nk_define_vdot_complex_(f16c, f32, f32c, nk_f16_to_f32_serial_)   // nk_vdot_f16c_serial_
nk_define_dot_(bf16, f32, f32, nk_bf16_to_f32_serial_)            // nk_dot_bf16_serial_
nk_define_dot_complex_(bf16c, f32, f32c, nk_bf16_to_f32_serial_)  // nk_dot_bf16c_serial_
nk_define_vdot_complex_(bf16c, f32, f32c, nk_bf16_to_f32_serial_) // nk_vdot_bf16c_serial_
nk_define_dot_(e4m3, f32, f32, nk_e4m3_to_f32_serial_)            // nk_dot_e4m3_serial_
nk_define_dot_(e5m2, f32, f32, nk_e5m2_to_f32_serial_)            // nk_dot_e5m2_serial_
nk_define_dot_(e2m3, f32, f32, nk_e2m3_to_f32_serial_)            // nk_dot_e2m3_serial_
nk_define_dot_(e3m2, f32, f32, nk_e3m2_to_f32_serial_)            // nk_dot_e3m2_serial_
nk_define_dot_(i8, i32, i32, nk_assign_from_to_)                  // nk_dot_i8_serial_
nk_define_dot_(u8, u32, u32, nk_assign_from_to_)                  // nk_dot_u8_serial_

#undef nk_define_dot_
#undef nk_define_dot_complex_
#undef nk_define_vdot_complex_

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_DOT

/*  Keep the serial instantiations below actually scalar, regardless of build type. See
 *  dots/serial.h for rationale. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

#pragma region F32 and F64 Floats

#if NUMKONG_DTYPE_F32
nk_define_dot_serial_(dot, f32, f64)
#endif
#if NUMKONG_DTYPE_F32C
nk_define_dot_serial_(dot, f32c, f64c)
nk_define_dot_serial_(vdot, f32c, f64c)
#endif

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

#if NUMKONG_DTYPE_F16
nk_define_dot_serial_(dot, f16, f32)
#endif
#if NUMKONG_DTYPE_F16C
nk_define_dot_serial_(dot, f16c, f32c)
nk_define_dot_serial_(vdot, f16c, f32c)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_dot_serial_(dot, bf16, f32)
#endif
#if NUMKONG_DTYPE_BF16C
nk_define_dot_serial_(dot, bf16c, f32c)
nk_define_dot_serial_(vdot, bf16c, f32c)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_dot_serial_(dot, e4m3, f32)
#endif
#if NUMKONG_DTYPE_E5M2
nk_define_dot_serial_(dot, e5m2, f32)
#endif
#if NUMKONG_DTYPE_E2M3
nk_define_dot_serial_(dot, e2m3, f32)
#endif
#if NUMKONG_DTYPE_E3M2
nk_define_dot_serial_(dot, e3m2, f32)
#endif

NUMKONG_API nk_status_t nk_dot_e2m1_serial(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n, nk_f32_t *result,
                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_e2m1_k);
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    nk_i32_t sum = 0; // twice every E2M1 value is an integer, so products sum exactly
    for (nk_size_t i = 0; i < n_bytes; ++i) {
        sum += nk_e2m1_nibble_to_i8x2_serial_(a[i] >> 4) * nk_e2m1_nibble_to_i8x2_serial_(b[i] >> 4);
        sum += nk_e2m1_nibble_to_i8x2_serial_(a[i] & 0x0F) * nk_e2m1_nibble_to_i8x2_serial_(b[i] & 0x0F);
    }
    *result = (nk_f32_t)sum * 0.25f;
    return nk_success_k;
}

#pragma endregion F16 and BF16 Floats

#pragma region I8 and U8 Integers

#if NUMKONG_DTYPE_I8
nk_define_dot_serial_(dot, i8, i32)
#endif
#if NUMKONG_DTYPE_U8
nk_define_dot_serial_(dot, u8, u32)
#endif

NUMKONG_API nk_status_t nk_dot_i4_serial(nk_i4x2_t const *a, nk_i4x2_t const *b, nk_size_t n, nk_i32_t *result,
                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_i4_k);
    // i4 values are packed as nibbles: two 4-bit signed values per byte.
    // Sign extension: (nibble ^ 8) - 8 maps [0,15] to [-8,7]
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    nk_i32_t sum = 0;
    for (nk_size_t i = 0; i < n_bytes; ++i) {
        nk_i32_t a_low = (nk_i32_t)nk_i4x2_low_(a[i]);
        nk_i32_t b_low = (nk_i32_t)nk_i4x2_low_(b[i]);
        nk_i32_t a_high = (nk_i32_t)nk_i4x2_high_(a[i]);
        nk_i32_t b_high = (nk_i32_t)nk_i4x2_high_(b[i]);
        sum += a_low * b_low + a_high * b_high;
    }
    *result = sum;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_u4_serial(nk_u4x2_t const *a, nk_u4x2_t const *b, nk_size_t n, nk_u32_t *result,
                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_u4_k);
    // u4 values are packed as nibbles: two 4-bit unsigned values per byte.
    // No sign extension needed - values are ∈ [0,15].
    nk_size_t const n_bytes = n / NUMKONG_NIBBLES_PER_BYTE;
    nk_u32_t sum = 0;
    for (nk_size_t i = 0; i < n_bytes; ++i) {
        nk_u32_t a_low = (nk_u32_t)nk_u4x2_low_(a[i]);
        nk_u32_t b_low = (nk_u32_t)nk_u4x2_low_(b[i]);
        nk_u32_t a_high = (nk_u32_t)nk_u4x2_high_(a[i]);
        nk_u32_t b_high = (nk_u32_t)nk_u4x2_high_(b[i]);
        sum += a_low * b_low + a_high * b_high;
    }
    *result = sum;
    return nk_success_k;
}

#pragma endregion I8 and U8 Integers

/*
 *  Double-precision dot-produce variants.
 *
 *  Implements Neumaier's Kahan-Babuška variant to minimize floating-point rounding errors. Unlike
 *  Kahan, Neumaier handles a term larger than the running sum, achieving O(1) error growth
 *  regardless of vector dimension.
 *
 *  Algorithm: For each term, compute t = sum + term, then:
 *
 *  @verbatim
 *  - If ‖sum‖ ≥ ‖term‖: c += (sum - t) + term  (lost low-order bits of term)
 *  - Else:              c += (term - t) + sum  (lost low-order bits of sum)
 *  @endverbatim
 *
 *  Neumaier, A. (1974). "Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen."
 */
#pragma region F32 and F64 Floats

NUMKONG_API nk_status_t nk_dot_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t i = 0; i != n; ++i) nk_dot2_f64_serial_(&sum, &compensation, a[i], b[i]);
    *result = nk_f64_compensated_sum_(sum, compensation);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_f64c_serial(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                           nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t sum_real = 0, sum_imag = 0, compensation_real = 0, compensation_imag = 0;
    for (nk_size_t i = 0; i != count_pairs; ++i) {
        nk_f64_t a_real = a_pairs[i].real, b_real = b_pairs[i].real;
        nk_f64_t a_imag = a_pairs[i].imag, b_imag = b_pairs[i].imag;
        nk_dot2_f64_serial_(&sum_real, &compensation_real, a_real, b_real);
        nk_dot2_f64_serial_(&sum_real, &compensation_real, -a_imag, b_imag);
        nk_dot2_f64_serial_(&sum_imag, &compensation_imag, a_real, b_imag);
        nk_dot2_f64_serial_(&sum_imag, &compensation_imag, a_imag, b_real);
    }
    result->real = nk_f64_compensated_sum_(sum_real, compensation_real);
    result->imag = nk_f64_compensated_sum_(sum_imag, compensation_imag);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_vdot_f64c_serial(nk_f64c_t const *a_pairs, nk_f64c_t const *b_pairs, nk_size_t count_pairs,
                                            nk_f64c_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t sum_real = 0, sum_imag = 0, compensation_real = 0, compensation_imag = 0;
    for (nk_size_t i = 0; i != count_pairs; ++i) {
        nk_f64_t a_real = a_pairs[i].real, b_real = b_pairs[i].real;
        nk_f64_t a_imag = a_pairs[i].imag, b_imag = b_pairs[i].imag;
        nk_dot2_f64_serial_(&sum_real, &compensation_real, a_real, b_real);
        nk_dot2_f64_serial_(&sum_real, &compensation_real, a_imag, b_imag);
        nk_dot2_f64_serial_(&sum_imag, &compensation_imag, a_real, b_imag);
        nk_dot2_f64_serial_(&sum_imag, &compensation_imag, -a_imag, b_real);
    }
    result->real = nk_f64_compensated_sum_(sum_real, compensation_real);
    result->imag = nk_f64_compensated_sum_(sum_imag, compensation_imag);
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_DOT

#endif // NUMKONG_TARGET_SERIAL

#undef nk_define_dot_serial_

typedef struct nk_dot_f64x2_state_serial_t {
    nk_f64_t sums[2];
    nk_f64_t compensations[2];
} nk_dot_f64x2_state_serial_t;

NUMKONG_INLINE void nk_dot_f64x2_init_serial(nk_dot_f64x2_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0;
    state->compensations[0] = 0, state->compensations[1] = 0;
}

NUMKONG_INLINE void nk_dot_f64x2_update_serial(nk_dot_f64x2_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                               nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_f64_t sum0 = state->sums[0], compensation0 = state->compensations[0];
    nk_f64_t sum1 = state->sums[1], compensation1 = state->compensations[1];
    nk_dot2_f64_serial_(&sum0, &compensation0, a.f64s[0], b.f64s[0]);
    nk_dot2_f64_serial_(&sum1, &compensation1, a.f64s[1], b.f64s[1]);

    state->sums[0] = sum0, state->sums[1] = sum1;
    state->compensations[0] = compensation0, state->compensations[1] = compensation1;
}

NUMKONG_INLINE void nk_dot_f64x2_finalize_serial(                                           //
    nk_dot_f64x2_state_serial_t const *state_a, nk_dot_f64x2_state_serial_t const *state_b, //
    nk_dot_f64x2_state_serial_t const *state_c, nk_dot_f64x2_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f64s[0] = nk_reduce_sum_f64_serial_(state_a->sums, state_a->compensations, 2);
    result->f64s[1] = nk_reduce_sum_f64_serial_(state_b->sums, state_b->compensations, 2);
    result->f64s[2] = nk_reduce_sum_f64_serial_(state_c->sums, state_c->compensations, 2);
    result->f64s[3] = nk_reduce_sum_f64_serial_(state_d->sums, state_d->compensations, 2);
}

typedef struct nk_dot_f32x4_state_serial_t {
    nk_f64_t sums[4];
} nk_dot_f32x4_state_serial_t;

NUMKONG_INLINE void nk_dot_f32x4_init_serial(nk_dot_f32x4_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0, state->sums[2] = 0, state->sums[3] = 0;
}

NUMKONG_INLINE void nk_dot_f32x4_update_serial(nk_dot_f32x4_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                               nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_f64_t sum0 = state->sums[0];
    nk_f64_t sum1 = state->sums[1];
    nk_f64_t sum2 = state->sums[2];
    nk_f64_t sum3 = state->sums[3];
    sum0 += (nk_f64_t)a.f32s[0] * b.f32s[0], sum1 += (nk_f64_t)a.f32s[1] * b.f32s[1];
    sum2 += (nk_f64_t)a.f32s[2] * b.f32s[2], sum3 += (nk_f64_t)a.f32s[3] * b.f32s[3];
    state->sums[0] = sum0, state->sums[1] = sum1, state->sums[2] = sum2, state->sums[3] = sum3;
}

NUMKONG_INLINE void nk_dot_f32x4_finalize_serial(                                           //
    nk_dot_f32x4_state_serial_t const *state_a, nk_dot_f32x4_state_serial_t const *state_b, //
    nk_dot_f32x4_state_serial_t const *state_c, nk_dot_f32x4_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b256_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f64s[0] = state_a->sums[0] + state_a->sums[1] + state_a->sums[2] + state_a->sums[3];
    result->f64s[1] = state_b->sums[0] + state_b->sums[1] + state_b->sums[2] + state_b->sums[3];
    result->f64s[2] = state_c->sums[0] + state_c->sums[1] + state_c->sums[2] + state_c->sums[3];
    result->f64s[3] = state_d->sums[0] + state_d->sums[1] + state_d->sums[2] + state_d->sums[3];
}

#pragma endregion F32 and F64 Floats

#pragma region F16 and BF16 Floats

typedef struct nk_dot_f16x8_state_serial_t {
    nk_f32_t sums[4];
} nk_dot_f16x8_state_serial_t;

NUMKONG_INLINE void nk_dot_f16x8_init_serial(nk_dot_f16x8_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0, state->sums[2] = 0, state->sums[3] = 0;
}

NUMKONG_INLINE void nk_dot_f16x8_update_serial(nk_dot_f16x8_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                               nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_f32_t sum0 = state->sums[0], sum1 = state->sums[1], sum2 = state->sums[2], sum3 = state->sums[3];
    for (nk_size_t i = 0; i < 8; i += 4) {
        nk_f32_t a0, a1, a2, a3, b0, b1, b2, b3;
        nk_f16_to_f32_serial_(a.f16s + i + 0, &a0), nk_f16_to_f32_serial_(a.f16s + i + 1, &a1);
        nk_f16_to_f32_serial_(a.f16s + i + 2, &a2), nk_f16_to_f32_serial_(a.f16s + i + 3, &a3);
        nk_f16_to_f32_serial_(b.f16s + i + 0, &b0), nk_f16_to_f32_serial_(b.f16s + i + 1, &b1);
        nk_f16_to_f32_serial_(b.f16s + i + 2, &b2), nk_f16_to_f32_serial_(b.f16s + i + 3, &b3);
        sum0 += a0 * b0, sum1 += a1 * b1, sum2 += a2 * b2, sum3 += a3 * b3;
    }
    state->sums[0] = sum0, state->sums[1] = sum1, state->sums[2] = sum2, state->sums[3] = sum3;
}

NUMKONG_INLINE void nk_dot_f16x8_finalize_serial(                                           //
    nk_dot_f16x8_state_serial_t const *state_a, nk_dot_f16x8_state_serial_t const *state_b, //
    nk_dot_f16x8_state_serial_t const *state_c, nk_dot_f16x8_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = state_a->sums[0] + state_a->sums[1] + state_a->sums[2] + state_a->sums[3];
    result->f32s[1] = state_b->sums[0] + state_b->sums[1] + state_b->sums[2] + state_b->sums[3];
    result->f32s[2] = state_c->sums[0] + state_c->sums[1] + state_c->sums[2] + state_c->sums[3];
    result->f32s[3] = state_d->sums[0] + state_d->sums[1] + state_d->sums[2] + state_d->sums[3];
}

typedef struct nk_dot_through_f32x4_state_serial_t {
    nk_f32_t sums[4];
} nk_dot_through_f32x4_state_serial_t;

NUMKONG_INLINE void nk_dot_through_f32x4_init_serial(nk_dot_through_f32x4_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0, state->sums[2] = 0, state->sums[3] = 0;
}

NUMKONG_INLINE void nk_dot_through_f32x4_update_serial(nk_dot_through_f32x4_state_serial_t *state, nk_b128_vec_t a,
                                                       nk_b128_vec_t b, nk_size_t depth_offset,
                                                       nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    state->sums[0] += a.f32s[0] * b.f32s[0];
    state->sums[1] += a.f32s[1] * b.f32s[1];
    state->sums[2] += a.f32s[2] * b.f32s[2];
    state->sums[3] += a.f32s[3] * b.f32s[3];
}

NUMKONG_INLINE void nk_dot_through_f32x4_finalize_serial(                                                   //
    nk_dot_through_f32x4_state_serial_t const *state_a, nk_dot_through_f32x4_state_serial_t const *state_b, //
    nk_dot_through_f32x4_state_serial_t const *state_c, nk_dot_through_f32x4_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = state_a->sums[0] + state_a->sums[1] + state_a->sums[2] + state_a->sums[3];
    result->f32s[1] = state_b->sums[0] + state_b->sums[1] + state_b->sums[2] + state_b->sums[3];
    result->f32s[2] = state_c->sums[0] + state_c->sums[1] + state_c->sums[2] + state_c->sums[3];
    result->f32s[3] = state_d->sums[0] + state_d->sums[1] + state_d->sums[2] + state_d->sums[3];
}

typedef struct nk_dot_bf16x8_state_serial_t {
    nk_f32_t sums[4];
} nk_dot_bf16x8_state_serial_t;

NUMKONG_INLINE void nk_dot_bf16x8_init_serial(nk_dot_bf16x8_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0, state->sums[2] = 0, state->sums[3] = 0;
}

NUMKONG_INLINE void nk_dot_bf16x8_update_serial(nk_dot_bf16x8_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_f32_t sum0 = state->sums[0], sum1 = state->sums[1], sum2 = state->sums[2], sum3 = state->sums[3];
    for (nk_size_t i = 0; i < 8; i += 4) {
        nk_f32_t a0, a1, a2, a3, b0, b1, b2, b3;
        nk_bf16_to_f32_serial_(a.bf16s + i + 0, &a0), nk_bf16_to_f32_serial_(a.bf16s + i + 1, &a1);
        nk_bf16_to_f32_serial_(a.bf16s + i + 2, &a2), nk_bf16_to_f32_serial_(a.bf16s + i + 3, &a3);
        nk_bf16_to_f32_serial_(b.bf16s + i + 0, &b0), nk_bf16_to_f32_serial_(b.bf16s + i + 1, &b1);
        nk_bf16_to_f32_serial_(b.bf16s + i + 2, &b2), nk_bf16_to_f32_serial_(b.bf16s + i + 3, &b3);
        sum0 += a0 * b0, sum1 += a1 * b1, sum2 += a2 * b2, sum3 += a3 * b3;
    }
    state->sums[0] = sum0, state->sums[1] = sum1, state->sums[2] = sum2, state->sums[3] = sum3;
}

NUMKONG_INLINE void nk_dot_bf16x8_finalize_serial(                                            //
    nk_dot_bf16x8_state_serial_t const *state_a, nk_dot_bf16x8_state_serial_t const *state_b, //
    nk_dot_bf16x8_state_serial_t const *state_c, nk_dot_bf16x8_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = state_a->sums[0] + state_a->sums[1] + state_a->sums[2] + state_a->sums[3];
    result->f32s[1] = state_b->sums[0] + state_b->sums[1] + state_b->sums[2] + state_b->sums[3];
    result->f32s[2] = state_c->sums[0] + state_c->sums[1] + state_c->sums[2] + state_c->sums[3];
    result->f32s[3] = state_d->sums[0] + state_d->sums[1] + state_d->sums[2] + state_d->sums[3];
}

#pragma endregion F16 and BF16 Floats

#pragma region I8 and U8 Integers

typedef struct nk_dot_i8x16_state_serial_t {
    nk_i64_t sums[2];
} nk_dot_i8x16_state_serial_t;

NUMKONG_INLINE void nk_dot_i8x16_init_serial(nk_dot_i8x16_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0;
}

NUMKONG_INLINE void nk_dot_i8x16_update_serial(nk_dot_i8x16_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                               nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_i64_t sum0 = state->sums[0];
    nk_i64_t sum1 = state->sums[1];
    sum0 += (nk_i16_t)a.i8s[0] * (nk_i16_t)b.i8s[0], sum1 += (nk_i16_t)a.i8s[1] * (nk_i16_t)b.i8s[1];
    sum0 += (nk_i16_t)a.i8s[2] * (nk_i16_t)b.i8s[2], sum1 += (nk_i16_t)a.i8s[3] * (nk_i16_t)b.i8s[3];
    sum0 += (nk_i16_t)a.i8s[4] * (nk_i16_t)b.i8s[4], sum1 += (nk_i16_t)a.i8s[5] * (nk_i16_t)b.i8s[5];
    sum0 += (nk_i16_t)a.i8s[6] * (nk_i16_t)b.i8s[6], sum1 += (nk_i16_t)a.i8s[7] * (nk_i16_t)b.i8s[7];
    sum0 += (nk_i16_t)a.i8s[8] * (nk_i16_t)b.i8s[8], sum1 += (nk_i16_t)a.i8s[9] * (nk_i16_t)b.i8s[9];
    sum0 += (nk_i16_t)a.i8s[10] * (nk_i16_t)b.i8s[10], sum1 += (nk_i16_t)a.i8s[11] * (nk_i16_t)b.i8s[11];
    sum0 += (nk_i16_t)a.i8s[12] * (nk_i16_t)b.i8s[12], sum1 += (nk_i16_t)a.i8s[13] * (nk_i16_t)b.i8s[13];
    sum0 += (nk_i16_t)a.i8s[14] * (nk_i16_t)b.i8s[14], sum1 += (nk_i16_t)a.i8s[15] * (nk_i16_t)b.i8s[15];
    state->sums[0] = sum0, state->sums[1] = sum1;
}

NUMKONG_INLINE void nk_dot_i8x16_finalize_serial(                                           //
    nk_dot_i8x16_state_serial_t const *state_a, nk_dot_i8x16_state_serial_t const *state_b, //
    nk_dot_i8x16_state_serial_t const *state_c, nk_dot_i8x16_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->i32s[0] = (nk_i32_t)(state_a->sums[0] + state_a->sums[1]);
    result->i32s[1] = (nk_i32_t)(state_b->sums[0] + state_b->sums[1]);
    result->i32s[2] = (nk_i32_t)(state_c->sums[0] + state_c->sums[1]);
    result->i32s[3] = (nk_i32_t)(state_d->sums[0] + state_d->sums[1]);
}

typedef struct nk_dot_u8x16_state_serial_t {
    nk_u64_t sums[2];
} nk_dot_u8x16_state_serial_t;

NUMKONG_INLINE void nk_dot_u8x16_init_serial(nk_dot_u8x16_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0;
}

NUMKONG_INLINE void nk_dot_u8x16_update_serial(nk_dot_u8x16_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                               nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_u64_t sum0 = state->sums[0];
    nk_u64_t sum1 = state->sums[1];

    sum0 += (nk_u16_t)a.u8s[0] * (nk_u16_t)b.u8s[0], sum1 += (nk_u16_t)a.u8s[1] * (nk_u16_t)b.u8s[1];
    sum0 += (nk_u16_t)a.u8s[2] * (nk_u16_t)b.u8s[2], sum1 += (nk_u16_t)a.u8s[3] * (nk_u16_t)b.u8s[3];
    sum0 += (nk_u16_t)a.u8s[4] * (nk_u16_t)b.u8s[4], sum1 += (nk_u16_t)a.u8s[5] * (nk_u16_t)b.u8s[5];
    sum0 += (nk_u16_t)a.u8s[6] * (nk_u16_t)b.u8s[6], sum1 += (nk_u16_t)a.u8s[7] * (nk_u16_t)b.u8s[7];
    sum0 += (nk_u16_t)a.u8s[8] * (nk_u16_t)b.u8s[8], sum1 += (nk_u16_t)a.u8s[9] * (nk_u16_t)b.u8s[9];
    sum0 += (nk_u16_t)a.u8s[10] * (nk_u16_t)b.u8s[10], sum1 += (nk_u16_t)a.u8s[11] * (nk_u16_t)b.u8s[11];
    sum0 += (nk_u16_t)a.u8s[12] * (nk_u16_t)b.u8s[12], sum1 += (nk_u16_t)a.u8s[13] * (nk_u16_t)b.u8s[13];
    sum0 += (nk_u16_t)a.u8s[14] * (nk_u16_t)b.u8s[14], sum1 += (nk_u16_t)a.u8s[15] * (nk_u16_t)b.u8s[15];
    state->sums[0] = sum0, state->sums[1] = sum1;
}

NUMKONG_INLINE void nk_dot_u8x16_finalize_serial(                                           //
    nk_dot_u8x16_state_serial_t const *state_a, nk_dot_u8x16_state_serial_t const *state_b, //
    nk_dot_u8x16_state_serial_t const *state_c, nk_dot_u8x16_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->u32s[0] = (nk_u32_t)(state_a->sums[0] + state_a->sums[1]);
    result->u32s[1] = (nk_u32_t)(state_b->sums[0] + state_b->sums[1]);
    result->u32s[2] = (nk_u32_t)(state_c->sums[0] + state_c->sums[1]);
    result->u32s[3] = (nk_u32_t)(state_d->sums[0] + state_d->sums[1]);
}

#pragma endregion I8 and U8 Integers

#pragma region F16 and BF16 Floats

typedef struct nk_dot_e4m3x16_state_serial_t {
    nk_f32_t sums[4];
} nk_dot_e4m3x16_state_serial_t;

NUMKONG_INLINE void nk_dot_e4m3x16_init_serial(nk_dot_e4m3x16_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0, state->sums[2] = 0, state->sums[3] = 0;
}

NUMKONG_INLINE void nk_dot_e4m3x16_update_serial(nk_dot_e4m3x16_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_f32_t sum0 = state->sums[0];
    nk_f32_t sum1 = state->sums[1];
    nk_f32_t sum2 = state->sums[2];
    nk_f32_t sum3 = state->sums[3];
    nk_f32_t ai0, ai1, ai2, ai3;
    nk_f32_t bi0, bi1, bi2, bi3;
    for (nk_size_t i = 0; i != 16; i += 4) {
        nk_e4m3_to_f32_serial_(a.e4m3s + i, &ai0), nk_e4m3_to_f32_serial_(b.e4m3s + i, &bi0);
        nk_e4m3_to_f32_serial_(a.e4m3s + i + 1, &ai1), nk_e4m3_to_f32_serial_(b.e4m3s + i + 1, &bi1);
        nk_e4m3_to_f32_serial_(a.e4m3s + i + 2, &ai2), nk_e4m3_to_f32_serial_(b.e4m3s + i + 2, &bi2);
        nk_e4m3_to_f32_serial_(a.e4m3s + i + 3, &ai3), nk_e4m3_to_f32_serial_(b.e4m3s + i + 3, &bi3);
        sum0 += ai0 * bi0, sum1 += ai1 * bi1, sum2 += ai2 * bi2, sum3 += ai3 * bi3;
    }

    state->sums[0] = sum0, state->sums[1] = sum1, state->sums[2] = sum2, state->sums[3] = sum3;
}

NUMKONG_INLINE void nk_dot_e4m3x16_finalize_serial(                                             //
    nk_dot_e4m3x16_state_serial_t const *state_a, nk_dot_e4m3x16_state_serial_t const *state_b, //
    nk_dot_e4m3x16_state_serial_t const *state_c, nk_dot_e4m3x16_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = state_a->sums[0] + state_a->sums[1] + state_a->sums[2] + state_a->sums[3];
    result->f32s[1] = state_b->sums[0] + state_b->sums[1] + state_b->sums[2] + state_b->sums[3];
    result->f32s[2] = state_c->sums[0] + state_c->sums[1] + state_c->sums[2] + state_c->sums[3];
    result->f32s[3] = state_d->sums[0] + state_d->sums[1] + state_d->sums[2] + state_d->sums[3];
}

typedef struct nk_dot_e5m2x16_state_serial_t {
    nk_f32_t sums[4];
} nk_dot_e5m2x16_state_serial_t;

NUMKONG_INLINE void nk_dot_e5m2x16_init_serial(nk_dot_e5m2x16_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0, state->sums[2] = 0, state->sums[3] = 0;
}

NUMKONG_INLINE void nk_dot_e5m2x16_update_serial(nk_dot_e5m2x16_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_f32_t sum0 = state->sums[0];
    nk_f32_t sum1 = state->sums[1];
    nk_f32_t sum2 = state->sums[2];
    nk_f32_t sum3 = state->sums[3];
    nk_f32_t ai0, ai1, ai2, ai3;
    nk_f32_t bi0, bi1, bi2, bi3;
    for (nk_size_t i = 0; i != 16; i += 4) {
        nk_e5m2_to_f32_serial_(a.e5m2s + i, &ai0), nk_e5m2_to_f32_serial_(b.e5m2s + i, &bi0);
        nk_e5m2_to_f32_serial_(a.e5m2s + i + 1, &ai1), nk_e5m2_to_f32_serial_(b.e5m2s + i + 1, &bi1);
        nk_e5m2_to_f32_serial_(a.e5m2s + i + 2, &ai2), nk_e5m2_to_f32_serial_(b.e5m2s + i + 2, &bi2);
        nk_e5m2_to_f32_serial_(a.e5m2s + i + 3, &ai3), nk_e5m2_to_f32_serial_(b.e5m2s + i + 3, &bi3);
        sum0 += ai0 * bi0, sum1 += ai1 * bi1, sum2 += ai2 * bi2, sum3 += ai3 * bi3;
    }

    state->sums[0] = sum0, state->sums[1] = sum1, state->sums[2] = sum2, state->sums[3] = sum3;
}

NUMKONG_INLINE void nk_dot_e5m2x16_finalize_serial(                                             //
    nk_dot_e5m2x16_state_serial_t const *state_a, nk_dot_e5m2x16_state_serial_t const *state_b, //
    nk_dot_e5m2x16_state_serial_t const *state_c, nk_dot_e5m2x16_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = state_a->sums[0] + state_a->sums[1] + state_a->sums[2] + state_a->sums[3];
    result->f32s[1] = state_b->sums[0] + state_b->sums[1] + state_b->sums[2] + state_b->sums[3];
    result->f32s[2] = state_c->sums[0] + state_c->sums[1] + state_c->sums[2] + state_c->sums[3];
    result->f32s[3] = state_d->sums[0] + state_d->sums[1] + state_d->sums[2] + state_d->sums[3];
}

typedef struct nk_dot_e2m3x16_state_serial_t {
    nk_f32_t sums[4];
} nk_dot_e2m3x16_state_serial_t;

NUMKONG_INLINE void nk_dot_e2m3x16_init_serial(nk_dot_e2m3x16_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0, state->sums[2] = 0, state->sums[3] = 0;
}

NUMKONG_INLINE void nk_dot_e2m3x16_update_serial(nk_dot_e2m3x16_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_f32_t sum0 = state->sums[0];
    nk_f32_t sum1 = state->sums[1];
    nk_f32_t sum2 = state->sums[2];
    nk_f32_t sum3 = state->sums[3];
    nk_f32_t ai0, ai1, ai2, ai3;
    nk_f32_t bi0, bi1, bi2, bi3;
    for (nk_size_t i = 0; i != 16; i += 4) {
        nk_e2m3_to_f32_serial_(a.e2m3s + i, &ai0), nk_e2m3_to_f32_serial_(b.e2m3s + i, &bi0);
        nk_e2m3_to_f32_serial_(a.e2m3s + i + 1, &ai1), nk_e2m3_to_f32_serial_(b.e2m3s + i + 1, &bi1);
        nk_e2m3_to_f32_serial_(a.e2m3s + i + 2, &ai2), nk_e2m3_to_f32_serial_(b.e2m3s + i + 2, &bi2);
        nk_e2m3_to_f32_serial_(a.e2m3s + i + 3, &ai3), nk_e2m3_to_f32_serial_(b.e2m3s + i + 3, &bi3);
        sum0 += ai0 * bi0, sum1 += ai1 * bi1, sum2 += ai2 * bi2, sum3 += ai3 * bi3;
    }

    state->sums[0] = sum0, state->sums[1] = sum1, state->sums[2] = sum2, state->sums[3] = sum3;
}

NUMKONG_INLINE void nk_dot_e2m3x16_finalize_serial(                                             //
    nk_dot_e2m3x16_state_serial_t const *state_a, nk_dot_e2m3x16_state_serial_t const *state_b, //
    nk_dot_e2m3x16_state_serial_t const *state_c, nk_dot_e2m3x16_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = state_a->sums[0] + state_a->sums[1] + state_a->sums[2] + state_a->sums[3];
    result->f32s[1] = state_b->sums[0] + state_b->sums[1] + state_b->sums[2] + state_b->sums[3];
    result->f32s[2] = state_c->sums[0] + state_c->sums[1] + state_c->sums[2] + state_c->sums[3];
    result->f32s[3] = state_d->sums[0] + state_d->sums[1] + state_d->sums[2] + state_d->sums[3];
}

typedef struct nk_dot_e3m2x16_state_serial_t {
    nk_f32_t sums[4];
} nk_dot_e3m2x16_state_serial_t;

NUMKONG_INLINE void nk_dot_e3m2x16_init_serial(nk_dot_e3m2x16_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0, state->sums[2] = 0, state->sums[3] = 0;
}

NUMKONG_INLINE void nk_dot_e3m2x16_update_serial(nk_dot_e3m2x16_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_f32_t sum0 = state->sums[0];
    nk_f32_t sum1 = state->sums[1];
    nk_f32_t sum2 = state->sums[2];
    nk_f32_t sum3 = state->sums[3];
    nk_f32_t ai0, ai1, ai2, ai3;
    nk_f32_t bi0, bi1, bi2, bi3;
    for (nk_size_t i = 0; i != 16; i += 4) {
        nk_e3m2_to_f32_serial_(a.e3m2s + i, &ai0), nk_e3m2_to_f32_serial_(b.e3m2s + i, &bi0);
        nk_e3m2_to_f32_serial_(a.e3m2s + i + 1, &ai1), nk_e3m2_to_f32_serial_(b.e3m2s + i + 1, &bi1);
        nk_e3m2_to_f32_serial_(a.e3m2s + i + 2, &ai2), nk_e3m2_to_f32_serial_(b.e3m2s + i + 2, &bi2);
        nk_e3m2_to_f32_serial_(a.e3m2s + i + 3, &ai3), nk_e3m2_to_f32_serial_(b.e3m2s + i + 3, &bi3);
        sum0 += ai0 * bi0, sum1 += ai1 * bi1, sum2 += ai2 * bi2, sum3 += ai3 * bi3;
    }

    state->sums[0] = sum0, state->sums[1] = sum1, state->sums[2] = sum2, state->sums[3] = sum3;
}

NUMKONG_INLINE void nk_dot_e3m2x16_finalize_serial(                                             //
    nk_dot_e3m2x16_state_serial_t const *state_a, nk_dot_e3m2x16_state_serial_t const *state_b, //
    nk_dot_e3m2x16_state_serial_t const *state_c, nk_dot_e3m2x16_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = state_a->sums[0] + state_a->sums[1] + state_a->sums[2] + state_a->sums[3];
    result->f32s[1] = state_b->sums[0] + state_b->sums[1] + state_b->sums[2] + state_b->sums[3];
    result->f32s[2] = state_c->sums[0] + state_c->sums[1] + state_c->sums[2] + state_c->sums[3];
    result->f32s[3] = state_d->sums[0] + state_d->sums[1] + state_d->sums[2] + state_d->sums[3];
}

/** E2M1 state: 16 nibbles, 8 bytes, per update, doubled values accumulated exactly in i32. */
typedef struct nk_dot_e2m1x16_state_serial_t {
    nk_i32_t sum;
} nk_dot_e2m1x16_state_serial_t;

NUMKONG_INLINE void nk_dot_e2m1x16_init_serial(nk_dot_e2m1x16_state_serial_t *state) { state->sum = 0; }

NUMKONG_INLINE void nk_dot_e2m1x16_update_serial(nk_dot_e2m1x16_state_serial_t *state, nk_b64_vec_t a, nk_b64_vec_t b,
                                                 nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_u8_t const *a_bytes = (nk_u8_t const *)&a.u64, *b_bytes = (nk_u8_t const *)&b.u64;
    nk_i32_t sum = state->sum;
    for (nk_size_t i = 0; i != 8; ++i) {
        sum += nk_e2m1_nibble_to_i8x2_serial_(a_bytes[i] >> 4) * nk_e2m1_nibble_to_i8x2_serial_(b_bytes[i] >> 4);
        sum += nk_e2m1_nibble_to_i8x2_serial_(a_bytes[i] & 0x0F) * nk_e2m1_nibble_to_i8x2_serial_(b_bytes[i] & 0x0F);
    }
    state->sum = sum;
}

NUMKONG_INLINE void nk_dot_e2m1x16_finalize_serial(                                             //
    nk_dot_e2m1x16_state_serial_t const *state_a, nk_dot_e2m1x16_state_serial_t const *state_b, //
    nk_dot_e2m1x16_state_serial_t const *state_c, nk_dot_e2m1x16_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = (nk_f32_t)state_a->sum * 0.25f;
    result->f32s[1] = (nk_f32_t)state_b->sum * 0.25f;
    result->f32s[2] = (nk_f32_t)state_c->sum * 0.25f;
    result->f32s[3] = (nk_f32_t)state_d->sum * 0.25f;
}

/** An F32 sum scaled by 2^exponent: exact block terms of any scales add without overflow or
 *  underflow, shedding only bits 2⁻¹⁴⁹ below the largest term, and round once at the end. */
typedef struct nk_cross_wide_sum_t {
    nk_f32_t sum;
    nk_i32_t exponent;
} nk_cross_wide_sum_t;

NUMKONG_INLINE void nk_cross_wide_add_serial_(nk_cross_wide_sum_t *state, nk_f32_t value,
                                              nk_i32_t exponent) NUMKONG_STREAMABLE_ {
    if (value == 0) return;
    if (state->sum == 0 || exponent > state->exponent)
        state->sum = nk_scale_f32_serial_(state->sum, state->exponent - exponent), state->exponent = exponent;
    else value = nk_scale_f32_serial_(value, exponent - state->exponent);
    state->sum += value;
}

/*  Metrics of one pair from its wide dot and wide squared norms, tensor scales applied, rounding
 *  once: the exact paths of block-scaled kernels finish through them. */

/** The dot product, rounded once; the norms go unused. */
NUMKONG_INLINE nk_f32_t nk_dot_from_wide_f32_serial_(nk_cross_wide_sum_t dot, nk_cross_wide_sum_t a_sumsq,
                                                     nk_cross_wide_sum_t b_sumsq) {
    nk_unused_(a_sumsq), nk_unused_(b_sumsq);
    return nk_scale_f32_serial_(dot.sum, dot.exponent);
}

/** The angular distance: 0 for two zero vectors, else 1 for a zero dot, else max(0, 1 − cosine),
 *  the norms' product halved through an even exponent; NaNs propagate. */
NUMKONG_INLINE nk_f32_t nk_angular_from_wide_f32_serial_(nk_cross_wide_sum_t dot, nk_cross_wide_sum_t a_sumsq,
                                                         nk_cross_wide_sum_t b_sumsq) {
    if (a_sumsq.sum == 0 && b_sumsq.sum == 0) return 0;
    if (dot.sum == 0) return 1;
    nk_i32_t dot_exponent, a_exponent, b_exponent;
    nk_f32_t const dot_mantissa = nk_split_f32_serial_(dot.sum, &dot_exponent);
    nk_f32_t norms_mantissa = nk_split_f32_serial_(a_sumsq.sum, &a_exponent) *
                              nk_split_f32_serial_(b_sumsq.sum, &b_exponent);
    nk_i32_t norms_exponent = a_exponent + a_sumsq.exponent + b_exponent + b_sumsq.exponent;
    if (norms_exponent & 1) norms_mantissa *= 2, norms_exponent -= 1;
    nk_f32_t const cosine = nk_scale_f32_serial_(dot_mantissa * nk_rsqrt_f32_serial_(norms_mantissa),
                                                 dot_exponent + dot.exponent - norms_exponent / 2);
    nk_f32_t const angular = 1 - cosine;
    return angular < 0 ? 0 : angular;
}

/** The euclidean distance: ‖a‖² + ‖b‖² − 2 · dot as a wide sum of split terms,
 *  clamped at zero, its root taken through an even exponent; NaNs propagate. */
NUMKONG_INLINE nk_f32_t nk_euclidean_from_wide_f32_serial_(nk_cross_wide_sum_t dot, nk_cross_wide_sum_t a_sumsq,
                                                           nk_cross_wide_sum_t b_sumsq) {
    nk_cross_wide_sum_t squares = {0, 0};
    nk_i32_t exponent;
    nk_f32_t mantissa = nk_split_f32_serial_(a_sumsq.sum, &exponent);
    nk_cross_wide_add_serial_(&squares, mantissa, exponent + a_sumsq.exponent);
    mantissa = nk_split_f32_serial_(b_sumsq.sum, &exponent);
    nk_cross_wide_add_serial_(&squares, mantissa, exponent + b_sumsq.exponent);
    mantissa = nk_split_f32_serial_(dot.sum, &exponent);
    nk_cross_wide_add_serial_(&squares, -mantissa, exponent + dot.exponent + 1);
    if (squares.sum != squares.sum) return squares.sum;
    if (squares.sum <= 0) return 0;
    if (squares.exponent & 1) squares.sum *= 2, squares.exponent -= 1;
    return nk_scale_f32_serial_(nk_sqrt_f32_serial_(squares.sum), squares.exponent / 2);
}

/** 128 NVFP4 values of one planar row as doubled codes, an exact i8 each, and their eight block
 *  scales in F32. */
typedef struct nk_dot_nvfp4x128_operand_serial_t {
    nk_i8_t values[128];
    nk_f32_t scales[8];
} nk_dot_nvfp4x128_operand_serial_t;

/** Exact block partials times exact scale products, relative to both tensor scales, times 4. */
typedef struct nk_dot_nvfp4x128_state_serial_t {
    nk_f32_t sum;
} nk_dot_nvfp4x128_state_serial_t;

/** The first @p dimensions of a step, a multiple of 16; missing codes and scales read as zero. */
NUMKONG_INLINE void nk_partial_load_nvfp4x128_serial_(nk_nvfp4_cref_t source,
                                                      nk_dot_nvfp4x128_operand_serial_t *destination,
                                                      nk_size_t dimensions) {
    nk_u8_t const *codes = (nk_u8_t const *)source.elements;
    for (nk_size_t byte = 0; byte != 64; ++byte) {
        nk_u8_t const code = byte < dimensions / 2 ? codes[byte] : 0;
        destination->values[2 * byte] = nk_e2m1_nibble_to_i8x2_serial_((nk_u8_t)(code & 0x0F));
        destination->values[2 * byte + 1] = nk_e2m1_nibble_to_i8x2_serial_((nk_u8_t)(code >> 4));
    }
    for (nk_size_t block = 0; block != 8; ++block)
        if (block < dimensions / 16) nk_ue4m3_to_f32_serial_(source.scales + block, &destination->scales[block]);
        else destination->scales[block] = 0;
}

NUMKONG_INLINE void nk_load_nvfp4x128_serial_(nk_nvfp4_cref_t source, nk_dot_nvfp4x128_operand_serial_t *destination) {
    nk_partial_load_nvfp4x128_serial_(source, destination, 128);
}

NUMKONG_INLINE void nk_dot_nvfp4x128_init_serial(nk_dot_nvfp4x128_state_serial_t *state) { state->sum = 0; }

/** Each block partial is an integer of at most 2304, and its product with two scales is exact in
 *  F32. */
NUMKONG_INLINE void nk_dot_nvfp4x128_update_serial(nk_dot_nvfp4x128_state_serial_t *state,
                                                   nk_dot_nvfp4x128_operand_serial_t a,
                                                   nk_dot_nvfp4x128_operand_serial_t b, nk_size_t depth_offset,
                                                   nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    nk_f32_t sum = state->sum;
    for (nk_size_t block = 0; block != 8; ++block) {
        nk_i32_t partial = 0;
        for (nk_size_t i = block * 16; i != block * 16 + 16; ++i) partial += (nk_i32_t)a.values[i] * b.values[i];
        sum += (nk_f32_t)partial * (a.scales[block] * b.scales[block]);
    }
    state->sum = sum;
}

NUMKONG_INLINE void nk_dot_nvfp4x128_finalize_serial(                                               //
    nk_dot_nvfp4x128_state_serial_t const *state_a, nk_dot_nvfp4x128_state_serial_t const *state_b, //
    nk_dot_nvfp4x128_state_serial_t const *state_c, nk_dot_nvfp4x128_state_serial_t const *state_d, //
    nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->f32s[0] = state_a->sum * 0.25f, result->f32s[1] = state_b->sum * 0.25f;
    result->f32s[2] = state_c->sum * 0.25f, result->f32s[3] = state_d->sum * 0.25f;
}

/** Adds a step's squared differences to @p squares: each element is its doubled code times its
 *  block scale, exact in F32, times @p a_factor or @p b_factor, and the pair subtracts once. */
NUMKONG_INLINE void nk_dot_nvfp4x128_differences_update_serial(nk_f32_t *squares, nk_dot_nvfp4x128_operand_serial_t a,
                                                               nk_dot_nvfp4x128_operand_serial_t b, nk_f32_t a_factor,
                                                               nk_f32_t b_factor) {
    nk_f32_t sum = 0;
    for (nk_size_t i = 0; i != 128; ++i) {
        nk_f32_t const difference = (nk_f32_t)a.values[i] * a.scales[i / 16] * a_factor -
                                    (nk_f32_t)b.values[i] * b.scales[i / 16] * b_factor;
        sum += difference * difference;
    }
    *squares += sum;
}

/** The operand of 128 values of 1 under unit scales, whose dot with a row sums the row. */
NUMKONG_INLINE void nk_nvfp4x128_ones_serial_(nk_dot_nvfp4x128_operand_serial_t *destination) {
    for (nk_size_t i = 0; i != 128; ++i) destination->values[i] = 2;
    for (nk_size_t block = 0; block != 8; ++block) destination->scales[block] = 1;
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_nvfp4_serial(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                            nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_dot_nvfp4x128_state_serial_t state;
    nk_dot_nvfp4x128_operand_serial_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_nvfp4x128_init_serial(&state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_serial_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_serial_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_serial_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_serial_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_nvfp4x128_update_serial(&state, a_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_serial(&state, &state, &state, &state, n, &sums_vec);
    *result = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT

#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_nvfp4_serial(             //
    nk_nvfp4_cref_t const *data, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(count, nk_nvfp4_k);
    // Sums dot the run with ones and squares dot it with itself; other strides step one block
    nk_dot_nvfp4x128_state_serial_t sum_state, sumsq_state;
    nk_dot_nvfp4x128_operand_serial_t ones_operand, operand;
    nk_b128_vec_t sums_vec;
    nk_nvfp4x128_ones_serial_(&ones_operand);
    nk_dot_nvfp4x128_init_serial(&sum_state), nk_dot_nvfp4x128_init_serial(&sumsq_state);
    nk_size_t const step_dimensions = stride == 8 ? 128 : 16;
    for (nk_size_t dimensions = 0; dimensions < count; dimensions += step_dimensions) {
        nk_size_t const active_dimensions = count - dimensions < step_dimensions ? count - dimensions : step_dimensions;
        nk_nvfp4_cref_t source;
        source.elements = data->elements + dimensions / 16 * stride;
        source.scales = data->scales + dimensions / 16 * (stride / 8), source.tensor_scale = data->tensor_scale;
        if (active_dimensions == 128) nk_load_nvfp4x128_serial_(source, &operand);
        else nk_partial_load_nvfp4x128_serial_(source, &operand, active_dimensions);
        nk_dot_nvfp4x128_update_serial(&sum_state, operand, ones_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_serial(&sumsq_state, operand, operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_serial(&sum_state, &sumsq_state, &sum_state, &sumsq_state, count, &sums_vec);
    *sum_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], data->tensor_scale, NUMKONG_NULL);
    *sumsq_ptr = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], data->tensor_scale, data->tensor_scale);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE
#endif // NUMKONG_TARGET_SERIAL

/** One MX block of 32 values decoded to F32, exact for every MX element format, and its UE8M0
 *  scale code. */
typedef struct nk_dot_ue8m0_f32x32_operand_serial_t {
    nk_f32_t values[32];
    nk_u8_t scale;
} nk_dot_ue8m0_f32x32_operand_serial_t;

NUMKONG_INLINE void nk_load_mxfp4x32_serial_(nk_mxfp4_cref_t source,
                                             nk_dot_ue8m0_f32x32_operand_serial_t *destination) {
    for (nk_size_t i = 0; i != 32; ++i)
        destination->values[i] = nk_e2m1_load_f32_serial_((nk_u8_t const *)source.elements, i);
    destination->scale = *(nk_u8_t const *)source.scales;
}

NUMKONG_INLINE void nk_load_mxfp6e2m3x32_serial_(nk_mxfp6e2m3_cref_t source,
                                                 nk_dot_ue8m0_f32x32_operand_serial_t *destination) {
    for (nk_size_t i = 0; i != 32; ++i)
        destination->values[i] = nk_e2m3_load_f32_serial_((nk_u8_t const *)source.elements, i);
    destination->scale = *(nk_u8_t const *)source.scales;
}

NUMKONG_INLINE void nk_load_mxfp6e3m2x32_serial_(nk_mxfp6e3m2_cref_t source,
                                                 nk_dot_ue8m0_f32x32_operand_serial_t *destination) {
    for (nk_size_t i = 0; i != 32; ++i)
        destination->values[i] = nk_e3m2_load_f32_serial_((nk_u8_t const *)source.elements, i);
    destination->scale = *(nk_u8_t const *)source.scales;
}

NUMKONG_INLINE void nk_load_mxfp8e4m3x32_serial_(nk_mxfp8e4m3_cref_t source,
                                                 nk_dot_ue8m0_f32x32_operand_serial_t *destination) {
    for (nk_size_t i = 0; i != 32; ++i)
        destination->values[i] = nk_e4m3_load_f32_serial_((nk_u8_t const *)source.elements, i);
    destination->scale = *(nk_u8_t const *)source.scales;
}

NUMKONG_INLINE void nk_load_mxfp8e5m2x32_serial_(nk_mxfp8e5m2_cref_t source,
                                                 nk_dot_ue8m0_f32x32_operand_serial_t *destination) {
    for (nk_size_t i = 0; i != 32; ++i)
        destination->values[i] = nk_e5m2_load_f32_serial_((nk_u8_t const *)source.elements, i);
    destination->scale = *(nk_u8_t const *)source.scales;
}

NUMKONG_INLINE void nk_dot_ue8m0_init_serial(nk_cross_wide_sum_t *state) { state->sum = 0, state->exponent = 0; }

/** A block's F32 partial is exact for MXFP4 and MXFP6 and rounds for MXFP8; it joins the wide
 *  sum at two to its scale codes' sum less 254, 0x00 dropping it and 0xFF making it NaN. */
NUMKONG_INLINE void nk_dot_ue8m0_f32x32_update_serial(nk_cross_wide_sum_t *state,
                                                      nk_dot_ue8m0_f32x32_operand_serial_t a,
                                                      nk_dot_ue8m0_f32x32_operand_serial_t b, nk_size_t depth_offset,
                                                      nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    nk_f32_t partial = 0;
    for (nk_size_t i = 0; i != 32; ++i) partial += a.values[i] * b.values[i];
    if (a.scale == 0xFF || b.scale == 0xFF) {
        nk_fui32_t nan;
        nan.u = 0x7FC00000u, partial = nan.f;
    }
    else if (a.scale == 0 || b.scale == 0) return;
    nk_cross_wide_add_serial_(state, partial, (nk_i32_t)a.scale + b.scale - 254);
}

/** A block's squared differences: both blocks align to the larger scale code, so each difference
 *  subtracts before it rounds, and the F32 sum of squares joins the wide sum at twice that code
 *  less 254; a 0x00 scale reads its block as zeros and 0xFF makes the block NaN. */
NUMKONG_INLINE void nk_dot_ue8m0_f32x32_differences_update_serial(nk_cross_wide_sum_t *state,
                                                                  nk_dot_ue8m0_f32x32_operand_serial_t a,
                                                                  nk_dot_ue8m0_f32x32_operand_serial_t b,
                                                                  nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset), nk_unused_(active_dimensions);
    nk_u8_t const larger = a.scale > b.scale ? a.scale : b.scale;
    if (larger == 0) return;
    nk_f32_t partial = 0;
    if (larger == 0xFF) {
        nk_fui32_t nan;
        nan.u = 0x7FC00000u, partial = nan.f;
    }
    else {
        nk_f32_t const a_factor = a.scale ? nk_scale_f32_serial_(1, (nk_i32_t)a.scale - larger) : 0;
        nk_f32_t const b_factor = b.scale ? nk_scale_f32_serial_(1, (nk_i32_t)b.scale - larger) : 0;
        for (nk_size_t i = 0; i != 32; ++i) {
            nk_f32_t const difference = a.values[i] * a_factor - b.values[i] * b_factor;
            partial += difference * difference;
        }
    }
    nk_cross_wide_add_serial_(state, partial, 2 * (nk_i32_t)larger - 254);
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_DOT
NUMKONG_API nk_status_t nk_dot_mxfp4_serial(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                            nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_cross_wide_sum_t state;
    nk_dot_ue8m0_f32x32_operand_serial_t a_operand, b_operand;
    nk_dot_ue8m0_init_serial(&state);
    for (nk_size_t dimensions = 0; dimensions != n; dimensions += 32) {
        nk_load_mxfp4x32_serial_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
        nk_load_mxfp4x32_serial_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        nk_dot_ue8m0_f32x32_update_serial(&state, a_operand, b_operand, dimensions, 32);
    }
    *result = nk_dot_from_wide_f32_serial_(state, state, state);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e2m3_serial(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_cross_wide_sum_t state;
    nk_dot_ue8m0_f32x32_operand_serial_t a_operand, b_operand;
    nk_dot_ue8m0_init_serial(&state);
    for (nk_size_t dimensions = 0; dimensions != n; dimensions += 32) {
        nk_load_mxfp6e2m3x32_serial_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
        nk_load_mxfp6e2m3x32_serial_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        nk_dot_ue8m0_f32x32_update_serial(&state, a_operand, b_operand, dimensions, 32);
    }
    *result = nk_dot_from_wide_f32_serial_(state, state, state);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp6e3m2_serial(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_cross_wide_sum_t state;
    nk_dot_ue8m0_f32x32_operand_serial_t a_operand, b_operand;
    nk_dot_ue8m0_init_serial(&state);
    for (nk_size_t dimensions = 0; dimensions != n; dimensions += 32) {
        nk_load_mxfp6e3m2x32_serial_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand);
        nk_load_mxfp6e3m2x32_serial_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand);
        nk_dot_ue8m0_f32x32_update_serial(&state, a_operand, b_operand, dimensions, 32);
    }
    *result = nk_dot_from_wide_f32_serial_(state, state, state);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e4m3_serial(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_cross_wide_sum_t state;
    nk_dot_ue8m0_f32x32_operand_serial_t a_operand, b_operand;
    nk_dot_ue8m0_init_serial(&state);
    for (nk_size_t dimensions = 0; dimensions != n; dimensions += 32) {
        nk_load_mxfp8e4m3x32_serial_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
        nk_load_mxfp8e4m3x32_serial_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        nk_dot_ue8m0_f32x32_update_serial(&state, a_operand, b_operand, dimensions, 32);
    }
    *result = nk_dot_from_wide_f32_serial_(state, state, state);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_dot_mxfp8e5m2_serial(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                                nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_cross_wide_sum_t state;
    nk_dot_ue8m0_f32x32_operand_serial_t a_operand, b_operand;
    nk_dot_ue8m0_init_serial(&state);
    for (nk_size_t dimensions = 0; dimensions != n; dimensions += 32) {
        nk_load_mxfp8e5m2x32_serial_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
        nk_load_mxfp8e5m2x32_serial_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        nk_dot_ue8m0_f32x32_update_serial(&state, a_operand, b_operand, dimensions, 32);
    }
    *result = nk_dot_from_wide_f32_serial_(state, state, state);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_DOT
#endif // NUMKONG_TARGET_SERIAL

#pragma endregion F16 and BF16 Floats

#pragma region I8 and U8 Integers

/** U4x2 state: processes 16 nibbles, 8 bytes = 64 bits, per update. */
typedef struct nk_dot_u4x16_state_serial_t {
    nk_u64_t sums[2]; // sums[0]: low nibbles, sums[1]: high nibbles
} nk_dot_u4x16_state_serial_t;

NUMKONG_INLINE void nk_dot_u4x16_init_serial(nk_dot_u4x16_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0;
}

NUMKONG_INLINE void nk_dot_u4x16_update_serial(nk_dot_u4x16_state_serial_t *state, nk_b64_vec_t a, nk_b64_vec_t b,
                                               nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Process 8 bytes (16 nibbles total) using SWAR
    // Separate accumulators for low and high nibbles
    nk_u64_t sum_low = state->sums[0];
    nk_u64_t sum_high = state->sums[1];

    // Process all 8 bytes, extracting and multiplying nibbles
    for (nk_size_t i = 0; i < 8; i++) {
        nk_u8_t a_byte = a.u8s[i];
        nk_u8_t b_byte = b.u8s[i];

        // Extract low and high nibbles using SWAR masks
        nk_u8_t a_low = a_byte & 0x0F;
        nk_u8_t b_low = b_byte & 0x0F;
        nk_u8_t a_high = (a_byte >> 4) & 0x0F;
        nk_u8_t b_high = (b_byte >> 4) & 0x0F;

        // Accumulate products into separate accumulators
        sum_low += (nk_u32_t)a_low * (nk_u32_t)b_low;
        sum_high += (nk_u32_t)a_high * (nk_u32_t)b_high;
    }

    state->sums[0] = sum_low, state->sums[1] = sum_high;
}

NUMKONG_INLINE void nk_dot_u4x16_finalize_serial(nk_dot_u4x16_state_serial_t const *state_a,
                                                 nk_dot_u4x16_state_serial_t const *state_b,
                                                 nk_dot_u4x16_state_serial_t const *state_c,
                                                 nk_dot_u4x16_state_serial_t const *state_d, nk_size_t total_dimensions,
                                                 nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->u32s[0] = (nk_u32_t)(state_a->sums[0] + state_a->sums[1]);
    result->u32s[1] = (nk_u32_t)(state_b->sums[0] + state_b->sums[1]);
    result->u32s[2] = (nk_u32_t)(state_c->sums[0] + state_c->sums[1]);
    result->u32s[3] = (nk_u32_t)(state_d->sums[0] + state_d->sums[1]);
}

typedef struct nk_dot_i4x16_state_serial_t {
    nk_i64_t sums[2]; // sums[0]: low nibbles, sums[1]: high nibbles
} nk_dot_i4x16_state_serial_t;

NUMKONG_INLINE void nk_dot_i4x16_init_serial(nk_dot_i4x16_state_serial_t *state) {
    state->sums[0] = 0, state->sums[1] = 0;
}

NUMKONG_INLINE void nk_dot_i4x16_update_serial(nk_dot_i4x16_state_serial_t *state, nk_b64_vec_t a, nk_b64_vec_t b,
                                               nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    // Process 8 bytes (16 nibbles total) using SWAR with sign extension
    // Separate accumulators for low and high nibbles
    nk_i64_t sum_low = state->sums[0];
    nk_i64_t sum_high = state->sums[1];

    // Process all 8 bytes, extracting and multiplying signed nibbles
    for (nk_size_t i = 0; i < 8; i++) {
        nk_u8_t a_byte = a.u8s[i];
        nk_u8_t b_byte = b.u8s[i];

        // Extract nibbles and sign extend: (nibble ^ 8) - 8 maps [0,15] → [-8,7]
        nk_i8_t a_low = (nk_i8_t)(((a_byte & 0x0F) ^ 8) - 8);
        nk_i8_t b_low = (nk_i8_t)(((b_byte & 0x0F) ^ 8) - 8);
        nk_i8_t a_high = (nk_i8_t)((((a_byte >> 4) & 0x0F) ^ 8) - 8);
        nk_i8_t b_high = (nk_i8_t)((((b_byte >> 4) & 0x0F) ^ 8) - 8);

        // Accumulate products into separate accumulators
        sum_low += (nk_i32_t)a_low * (nk_i32_t)b_low;
        sum_high += (nk_i32_t)a_high * (nk_i32_t)b_high;
    }

    state->sums[0] = sum_low, state->sums[1] = sum_high;
}

NUMKONG_INLINE void nk_dot_i4x16_finalize_serial(nk_dot_i4x16_state_serial_t const *state_a,
                                                 nk_dot_i4x16_state_serial_t const *state_b,
                                                 nk_dot_i4x16_state_serial_t const *state_c,
                                                 nk_dot_i4x16_state_serial_t const *state_d, nk_size_t total_dimensions,
                                                 nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->i32s[0] = (nk_i32_t)(state_a->sums[0] + state_a->sums[1]);
    result->i32s[1] = (nk_i32_t)(state_b->sums[0] + state_b->sums[1]);
    result->i32s[2] = (nk_i32_t)(state_c->sums[0] + state_c->sums[1]);
    result->i32s[3] = (nk_i32_t)(state_d->sums[0] + state_d->sums[1]);
}

#pragma endregion I8 and U8 Integers

#pragma region Binary

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_DOT
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API nk_status_t nk_dot_u1_serial(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n_bits, nk_u32_t *result,
                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n_bits, nk_u1_k);
    nk_u32_t dot = 0;
    nk_size_t bytes = n_bits / NUMKONG_BITS_PER_BYTE;
    nk_u8_t const *a_bytes = (nk_u8_t const *)a;
    nk_u8_t const *b_bytes = (nk_u8_t const *)b;
    for (nk_size_t i = 0; i < bytes; ++i) dot += nk_u1x8_popcount_(a_bytes[i] & b_bytes[i]);
    *result = dot;
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_DOT
#endif // NUMKONG_TARGET_SERIAL

typedef struct nk_dot_u1x128_state_serial_t {
    nk_u32_t dot_count;
} nk_dot_u1x128_state_serial_t;

NUMKONG_INLINE void nk_dot_u1x128_init_serial(nk_dot_u1x128_state_serial_t *state) { state->dot_count = 0; }

NUMKONG_INLINE void nk_dot_u1x128_update_serial(nk_dot_u1x128_state_serial_t *state, nk_b128_vec_t a, nk_b128_vec_t b,
                                                nk_size_t depth_offset, nk_size_t active_dimensions) {
    nk_unused_(depth_offset);
    nk_unused_(active_dimensions);
    nk_u64_t and_low = a.u64s[0] & b.u64s[0];
    nk_u64_t and_high = a.u64s[1] & b.u64s[1];
    state->dot_count += (nk_u32_t)nk_u64_popcount_(and_low);
    state->dot_count += (nk_u32_t)nk_u64_popcount_(and_high);
}

NUMKONG_INLINE void nk_dot_u1x128_finalize_serial(nk_dot_u1x128_state_serial_t const *state_a,
                                                  nk_dot_u1x128_state_serial_t const *state_b,
                                                  nk_dot_u1x128_state_serial_t const *state_c,
                                                  nk_dot_u1x128_state_serial_t const *state_d,
                                                  nk_size_t total_dimensions, nk_b128_vec_t *result) {
    nk_unused_(total_dimensions);
    result->u32s[0] = state_a->dot_count;
    result->u32s[1] = state_b->dot_count;
    result->u32s[2] = state_c->dot_count;
    result->u32s[3] = state_d->dot_count;
}

#pragma endregion Binary

/*  Serial fallback sum helpers for progressive element-sum accumulation. The compensated symmetric
 *  GEMM macro piggybacks them on the depth loop's loaded vectors, avoiding a separate sum pass. */
#pragma region Stateful Element Sum Helpers for Compensated GEMM

/** i4x32 sum state for Haswell-layout i4 input, 32 nibbles in the 16 bytes of an nk_b128_vec_t. */
typedef struct nk_sum_i4x32_state_serial_t {
    nk_i64_t sum;
} nk_sum_i4x32_state_serial_t;

NUMKONG_INLINE void nk_sum_i4x32_init_serial(nk_sum_i4x32_state_serial_t *state) { state->sum = 0; }

NUMKONG_INLINE void nk_sum_i4x32_update_serial(nk_sum_i4x32_state_serial_t *state, nk_b128_vec_t v) {
    nk_u8_t const *d = (nk_u8_t const *)&v;
    for (int i = 0; i < 16; i++) {
        nk_i8_t low = (nk_i8_t)((d[i] & 0x0F) ^ 0x08) - 8; // sign-extend low nibble
        nk_i8_t high = (nk_i8_t)((d[i] >> 4) ^ 0x08) - 8;  // sign-extend high nibble
        state->sum += low + high;
    }
}

NUMKONG_INLINE nk_i32_t nk_sum_i4x32_finalize_serial(nk_sum_i4x32_state_serial_t const *state, nk_size_t count) {
    nk_unused_(count);
    return (nk_i32_t)state->sum;
}

#pragma endregion Stateful Element Sum Helpers

#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_DOT_SERIAL_H
