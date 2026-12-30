/**
 *  @file include/numkong/probability/serial.h
 *  @author Ash Vardanian
 *  @date October 20, 2023
 *  @brief Serial probability distribution similarity measures.
 *
 *  @sa c/numkong/probability.h
 */
#ifndef NUMKONG_PROBABILITY_SERIAL_H
#define NUMKONG_PROBABILITY_SERIAL_H

#include "numkong/types.h"         // `nk_f64_t`
#include "numkong/cast/serial.h"   // `nk_f16_to_f32_serial_`, `nk_bf16_to_f32_serial_`, `nk_assign_from_to_`
#include "numkong/scalar/serial.h" // `nk_sqrt_f32_serial_`, `nk_sqrt_f64_serial_`

#if !defined(NUMKONG_F64_DIVISION_EPSILON)
#define NUMKONG_F64_DIVISION_EPSILON (1e-15)
#endif

#if !defined(NUMKONG_F32_DIVISION_EPSILON)
#define NUMKONG_F32_DIVISION_EPSILON (1e-7f)
#endif

#if defined(__cplusplus)
extern "C" {
#endif

#define nk_define_probability_kullbackleibler_entries_(input_type, unpacked_type, accumulator_type, output_type, \
                                                       load_and_convert, epsilon, compute_log)                   \
    NUMKONG_API nk_status_t nk_kullbackleibler_##input_type##_serial(nk_##input_type##_t const *a,               \
                                                                     nk_##input_type##_t const *b, nk_size_t n,  \
                                                                     output_type *result, nk_stream_t stream) {  \
        if (stream) return nk_device_memory_mismatch_k;                                                          \
        nk_##accumulator_type##_t sum = 0;                                                                       \
        nk_##unpacked_type##_t a_value, b_value;                                                                 \
        for (nk_size_t i = 0; i != n; ++i) {                                                                     \
            load_and_convert(a + i, &a_value);                                                                   \
            load_and_convert(b + i, &b_value);                                                                   \
            sum += a_value * compute_log(nk_max_of_two(a_value, epsilon) / nk_max_of_two(b_value, epsilon));     \
        }                                                                                                        \
        *result = (output_type)sum;                                                                              \
        return nk_success_k;                                                                                     \
    }

#define nk_define_probability_jensenshannon_entries_(input_type, unpacked_type, accumulator_type, output_type, \
                                                     load_and_convert, epsilon, compute_log, compute_sqrt)     \
    NUMKONG_API nk_status_t nk_jensenshannon_##input_type##_serial(nk_##input_type##_t const *a,               \
                                                                   nk_##input_type##_t const *b, nk_size_t n,  \
                                                                   output_type *result, nk_stream_t stream) {  \
        if (stream) return nk_device_memory_mismatch_k;                                                        \
        nk_##accumulator_type##_t sum = 0;                                                                     \
        nk_##unpacked_type##_t a_value, b_value;                                                               \
        for (nk_size_t i = 0; i != n; ++i) {                                                                   \
            load_and_convert(a + i, &a_value);                                                                 \
            load_and_convert(b + i, &b_value);                                                                 \
            nk_##unpacked_type##_t midpoint_value = nk_max_of_two((a_value + b_value) / 2, epsilon);           \
            sum += a_value * compute_log(nk_max_of_two(a_value, epsilon) / midpoint_value);                    \
            sum += b_value * compute_log(nk_max_of_two(b_value, epsilon) / midpoint_value);                    \
        }                                                                                                      \
        output_type sum_half = ((output_type)sum / 2);                                                         \
        *result = compute_sqrt(sum_half);                                                                      \
        return nk_success_k;                                                                                   \
    }

/**
 *  @brief Computes log(x) for any positive float using IEEE 754 bit extraction and a
 *      fast-converging series expansion.
 *
 *  Exploits the IEEE 754 representation to extract the exponent and mantissa, as log(x) = log(2) ×
 *  exponent + log(mantissa). The mantissa is reduced to the range [√2/2, √2] for optimal
 *  convergence. The transformation u = (m − 1) / (m + 1) converges much faster than the classic
 *  Mercator series, since u is bounded to approximately [−0.17, 0.17] after range reduction.
 *
 *  Maximum relative error is approximately 0.00001% across all positive floats, roughly 300,000×
 *  more accurate than the 3-term Mercator series, which also only converges for inputs in (0, 2).
 *
 *  @see Logarithm power series: https://en.wikipedia.org/wiki/Logarithm#Power_series
 */
NUMKONG_INLINE nk_f32_t nk_f32_log_serial_(nk_f32_t x) NUMKONG_STREAMABLE_ {
    nk_fui32_t conv;
    conv.f = x;
    int exp = ((conv.u >> 23) & 0xFF) - 127;
    conv.u = (conv.u & 0x007FFFFF) | 0x3F800000; // mantissa ∈ [1, 2)
    nk_f32_t m = conv.f;
    // Range reduction: if m > √2, halve it and increment exponent
    if (m > 1.41421356f) m *= 0.5f, exp++;
    // Use (m-1)/(m+1) transformation for faster convergence
    nk_f32_t u = (m - 1.0f) / (m + 1.0f);
    nk_f32_t u2 = u * u;
    // log(m) = 2 × (u + u³/3 + u⁵/5 + u⁷/7)
    nk_f32_t log_m = 2.0f * u * (1.0f + u2 * (0.3333333333f + u2 * (0.2f + u2 * 0.142857143f)));
    return (nk_f32_t)exp * NUMKONG_F32_LN2_ + log_m;
}

/**
 *  @brief Computes log(x) for any positive double using IEEE 754 bit extraction and a
 *      fast-converging series expansion.
 *
 *  Exploits the IEEE 754 representation to extract the 11-bit exponent and 52-bit mantissa, as
 *  log(x) = log(2) × exponent + log(mantissa). The mantissa is reduced to the range [√2/2, √2] for
 *  optimal convergence. The transformation u = (m − 1) / (m + 1) converges much faster than the
 *  classic Mercator series, since u stays within about [−0.17, 0.17] after range reduction.
 *
 *  Uses more series terms than the f32 version to achieve near-full f64 precision, with a maximum
 *  relative error of approximately 0.00000000000001% across all positive doubles.
 *
 *  @see Logarithm power series: https://en.wikipedia.org/wiki/Logarithm#Power_series
 */
NUMKONG_INLINE nk_f64_t nk_f64_log_serial_(nk_f64_t x) {
    nk_fui64_t conv;
    conv.f = x;
    int exp = ((conv.u >> 52) & 0x7FF) - 1023;
    conv.u = (conv.u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL; // mantissa ∈ [1, 2)
    nk_f64_t m = conv.f;
    // Range reduction: if m > √2, halve it and increment exponent
    if (m > 1.4142135623730950488) m *= 0.5, exp++;
    // Use (m-1)/(m+1) transformation for faster convergence
    nk_f64_t u = (m - 1.0) / (m + 1.0);
    nk_f64_t u2 = u * u;
    // 14-term Horner: P(u²) = 1 + u²/3 + u⁴/5 + ... + u²⁶/27, matching SIMD
    nk_f64_t poly = 1.0 / 27.0;
    poly = u2 * poly + 1.0 / 25.0;
    poly = u2 * poly + 1.0 / 23.0;
    poly = u2 * poly + 1.0 / 21.0;
    poly = u2 * poly + 1.0 / 19.0;
    poly = u2 * poly + 1.0 / 17.0;
    poly = u2 * poly + 1.0 / 15.0;
    poly = u2 * poly + 1.0 / 13.0;
    poly = u2 * poly + 1.0 / 11.0;
    poly = u2 * poly + 1.0 / 9.0;
    poly = u2 * poly + 1.0 / 7.0;
    poly = u2 * poly + 1.0 / 5.0;
    poly = u2 * poly + 1.0 / 3.0;
    poly = u2 * poly + 1.0;
    return (nk_f64_t)exp * NUMKONG_F64_LN2_ + 2.0 * u * poly;
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_PROBABILITY
#if NUMKONG_DTYPE_F32
nk_define_probability_kullbackleibler_entries_(f32, f32, f64, nk_f64_t, nk_assign_from_to_,
                                               NUMKONG_F32_DIVISION_EPSILON, nk_f32_log_serial_)
nk_define_probability_jensenshannon_entries_(f32, f32, f64, nk_f64_t, nk_assign_from_to_, NUMKONG_F32_DIVISION_EPSILON,
                                             nk_f32_log_serial_, nk_sqrt_f64_serial_)
#endif

#if NUMKONG_DTYPE_F16
nk_define_probability_kullbackleibler_entries_(f16, f32, f32, nk_f32_t, nk_f16_to_f32_serial_,
                                               NUMKONG_F32_DIVISION_EPSILON, nk_f32_log_serial_)
nk_define_probability_jensenshannon_entries_(f16, f32, f32, nk_f32_t, nk_f16_to_f32_serial_,
                                             NUMKONG_F32_DIVISION_EPSILON, nk_f32_log_serial_, nk_sqrt_f32_serial_)
#endif

#if NUMKONG_DTYPE_BF16
nk_define_probability_kullbackleibler_entries_(bf16, f32, f32, nk_f32_t, nk_bf16_to_f32_serial_,
                                               NUMKONG_F32_DIVISION_EPSILON, nk_f32_log_serial_)
nk_define_probability_jensenshannon_entries_(bf16, f32, f32, nk_f32_t, nk_bf16_to_f32_serial_,
                                             NUMKONG_F32_DIVISION_EPSILON, nk_f32_log_serial_, nk_sqrt_f32_serial_)
#endif

NUMKONG_API nk_status_t nk_kullbackleibler_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                      nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Use Kahan summation for higher numerical stability in long distributions
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f64_t a_value = a[i], b_value = b[i];
        nk_f64_t term = a_value * nk_f64_log_serial_(nk_max_of_two(a_value, NUMKONG_F64_DIVISION_EPSILON) /
                                                     nk_max_of_two(b_value, NUMKONG_F64_DIVISION_EPSILON));
        nk_f64_t provisional_sum = sum + term;
        compensation += (nk_f64_abs_(sum) >= nk_f64_abs_(term)) ? ((sum - provisional_sum) + term)
                                                                : ((term - provisional_sum) + sum);
        sum = provisional_sum;
    }
    *result = nk_f64_compensated_sum_(sum, compensation);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f64_serial(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Use Kahan summation for higher numerical stability in long distributions
    nk_f64_t sum = 0, compensation = 0;
    for (nk_size_t i = 0; i != n; ++i) {
        nk_f64_t a_value = a[i], b_value = b[i];
        nk_f64_t mi = nk_max_of_two((a_value + b_value) / 2, NUMKONG_F64_DIVISION_EPSILON);
        nk_f64_t term_a = a_value * nk_f64_log_serial_(nk_max_of_two(a_value, NUMKONG_F64_DIVISION_EPSILON) / mi);
        nk_f64_t provisional_sum = sum + term_a;
        compensation += (nk_f64_abs_(sum) >= nk_f64_abs_(term_a)) ? ((sum - provisional_sum) + term_a)
                                                                  : ((term_a - provisional_sum) + sum);
        sum = provisional_sum;
        nk_f64_t term_b = b_value * nk_f64_log_serial_(nk_max_of_two(b_value, NUMKONG_F64_DIVISION_EPSILON) / mi);
        provisional_sum = sum + term_b;
        compensation += (nk_f64_abs_(sum) >= nk_f64_abs_(term_b)) ? ((sum - provisional_sum) + term_b)
                                                                  : ((term_b - provisional_sum) + sum);
        sum = provisional_sum;
    }
    nk_f64_t sum_half = nk_f64_compensated_sum_(sum, compensation) / 2;
    *result = nk_sqrt_f64_serial_(sum_half);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_PROBABILITY
#endif // NUMKONG_TARGET_SERIAL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_PROBABILITY_SERIAL_H
