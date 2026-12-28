/**
 *  @file include/numkong/probability/skylake.h
 *  @author Ash Vardanian
 *  @date October 20, 2023
 *  @brief Skylake-accelerated probability distribution similarity measures.
 *
 *  @sa c/numkong/probability.h
 */
#ifndef NUMKONG_PROBABILITY_SKYLAKE_H
#define NUMKONG_PROBABILITY_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/types.h"              // `nk_f64_t`
#include "numkong/probability/serial.h" // `NUMKONG_F32_DIVISION_EPSILON`
#include "numkong/spatial/skylake.h"    // `nk_f64_t`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

NUMKONG_INLINE __m512 nk_log2_f32x16_skylake_(__m512 x) {
    // Extract the exponent and mantissa: x = 2^exp × m, m ∈ [1, 2)
    __m512 one_f32x16 = _mm512_set1_ps(1.0f);
    __m512 exponent_f32x16 = _mm512_getexp_ps(x);
    __m512 mantissa_f32x16 = _mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);

    // Compute log2(m) using the s-series: s = (m-1)/(m+1), s ∈ [0, 1/3] for m ∈ [1, 2)
    // log2(m) = (2/ln2) × s × (1 + s²/3 + s⁴/5 + s⁶/7 + s⁸/9)
    __m512 s_f32x16 = _mm512_div_ps(_mm512_sub_ps(mantissa_f32x16, one_f32x16),
                                    _mm512_add_ps(mantissa_f32x16, one_f32x16));
    __m512 s2_f32x16 = _mm512_mul_ps(s_f32x16, s_f32x16);
    __m512 series_f32x16 = _mm512_set1_ps(0.111111111f);                                     // 1/9
    series_f32x16 = _mm512_fmadd_ps(series_f32x16, s2_f32x16, _mm512_set1_ps(0.142857143f)); // 1/7
    series_f32x16 = _mm512_fmadd_ps(series_f32x16, s2_f32x16, _mm512_set1_ps(0.2f));         // 1/5
    series_f32x16 = _mm512_fmadd_ps(series_f32x16, s2_f32x16, _mm512_set1_ps(0.333333333f)); // 1/3
    series_f32x16 = _mm512_fmadd_ps(series_f32x16, s2_f32x16, one_f32x16);                   // 1
    // log2(m) = (2/ln2) × s × series
    __m512 log2m_f32x16 = _mm512_mul_ps(_mm512_set1_ps(2.885390081777927f), _mm512_mul_ps(s_f32x16, series_f32x16));
    return _mm512_add_ps(log2m_f32x16, exponent_f32x16);
}

NUMKONG_INLINE __m512d nk_log2_f64x8_skylake_(__m512d x) {
    // Extract the exponent and mantissa: x = 2^exp × m, m ∈ [1, 2)
    __m512d one_f64x8 = _mm512_set1_pd(1.0);
    __m512d two_f64x8 = _mm512_set1_pd(2.0);
    __m512d exponent_f64x8 = _mm512_getexp_pd(x);
    __m512d mantissa_f64x8 = _mm512_getmant_pd(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);

    // Compute log2(m) using the s-series: s = (m-1)/(m+1), s ∈ [0, 1/3] for m ∈ [1, 2)
    // ln(m) = 2 × s × (1 + s²/3 + s⁴/5 + s⁶/7 + ...) converges fast since s² ≤ 1/9
    // log2(m) = ln(m) × log2(e)
    __m512d s_f64x8 = _mm512_div_pd(_mm512_sub_pd(mantissa_f64x8, one_f64x8), _mm512_add_pd(mantissa_f64x8, one_f64x8));
    __m512d s2_f64x8 = _mm512_mul_pd(s_f64x8, s_f64x8);

    // Polynomial P(s²) = 1 + s²/3 + s⁴/5 + ... using Horner's method
    // 14 terms (k=0..13) achieves ~1 ULP accuracy for f64
    __m512d poly_f64x8 = _mm512_set1_pd(1.0 / 27.0); // 1/(2*13+1)
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 25.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 23.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 21.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 19.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 17.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 15.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 13.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 11.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 9.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 7.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 5.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0 / 3.0));
    poly_f64x8 = _mm512_fmadd_pd(s2_f64x8, poly_f64x8, _mm512_set1_pd(1.0));

    // ln(m) = 2 × s × P(s²), then log2(m) = ln(m) × log2(e)
    __m512d ln_m_f64x8 = _mm512_mul_pd(_mm512_mul_pd(two_f64x8, s_f64x8), poly_f64x8);
    __m512d log2e_f64x8 = _mm512_set1_pd(NUMKONG_F64_LOG2E_); // 1/ln(2)
    __m512d log2_m_f64x8 = _mm512_mul_pd(ln_m_f64x8, log2e_f64x8);

    // log2(x) = exponent + log2(m)
    return _mm512_add_pd(exponent_f64x8, log2_m_f64x8);
}

#if NUMKONG_TARGET_SKYLAKE
#if NUMKONG_FAMILY_PROBABILITY

NUMKONG_API nk_status_t nk_kullbackleibler_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512d sum_low_f64x8 = _mm512_setzero_pd(), sum_high_f64x8 = _mm512_setzero_pd();
    nk_f32_t epsilon = NUMKONG_F32_DIVISION_EPSILON;
    __m512 epsilon_f32x16 = _mm512_set1_ps(epsilon);
    __m512 a_f32x16, b_f32x16;

nk_kullbackleibler_f32_skylake_cycle:
    if (n < 16) {
        __mmask16 tail_m16 = (__mmask16)_bzhi_u32(0xFFFF, n);
        a_f32x16 = _mm512_maskz_loadu_ps(tail_m16, a);
        b_f32x16 = _mm512_maskz_loadu_ps(tail_m16, b);
        n = 0;
    }
    else {
        a_f32x16 = _mm512_loadu_ps(a);
        b_f32x16 = _mm512_loadu_ps(b);
        a += 16, b += 16, n -= 16;
    }
    __m512 ratio_f32x16 = _mm512_div_ps(_mm512_max_ps(a_f32x16, epsilon_f32x16),
                                        _mm512_max_ps(b_f32x16, epsilon_f32x16));
    __m512 contribution_f32x16 = _mm512_mul_ps(a_f32x16, nk_log2_f32x16_skylake_(ratio_f32x16));
    sum_low_f64x8 = _mm512_add_pd(sum_low_f64x8, _mm512_cvtps_pd(_mm512_castps512_ps256(contribution_f32x16)));
    sum_high_f64x8 = _mm512_add_pd(sum_high_f64x8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(contribution_f32x16, 1)));
    if (n) goto nk_kullbackleibler_f32_skylake_cycle;

    *result = _mm512_reduce_add_pd(_mm512_add_pd(sum_low_f64x8, sum_high_f64x8)) * NUMKONG_F64_LN2_;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512d sum_low_f64x8 = _mm512_setzero_pd(), sum_high_f64x8 = _mm512_setzero_pd();
    nk_f32_t epsilon = NUMKONG_F32_DIVISION_EPSILON;
    __m512 epsilon_f32x16 = _mm512_set1_ps(epsilon);
    __m512 a_f32x16, b_f32x16;

nk_jensenshannon_f32_skylake_cycle:
    if (n < 16) {
        __mmask16 tail_m16 = (__mmask16)_bzhi_u32(0xFFFF, n);
        a_f32x16 = _mm512_maskz_loadu_ps(tail_m16, a);
        b_f32x16 = _mm512_maskz_loadu_ps(tail_m16, b);
        n = 0;
    }
    else {
        a_f32x16 = _mm512_loadu_ps(a);
        b_f32x16 = _mm512_loadu_ps(b);
        a += 16, b += 16, n -= 16;
    }
    __m512 mean_f32x16 = _mm512_mul_ps(_mm512_add_ps(a_f32x16, b_f32x16), _mm512_set1_ps(0.5f));
    __m512 clamped_mean_f32x16 = _mm512_max_ps(mean_f32x16, epsilon_f32x16);
    __m512 ratio_a_f32x16 = _mm512_div_ps(_mm512_max_ps(a_f32x16, epsilon_f32x16), clamped_mean_f32x16);
    __m512 ratio_b_f32x16 = _mm512_div_ps(_mm512_max_ps(b_f32x16, epsilon_f32x16), clamped_mean_f32x16);
    __m512 log_ratio_a_f32x16 = nk_log2_f32x16_skylake_(ratio_a_f32x16);
    __m512 log_ratio_b_f32x16 = nk_log2_f32x16_skylake_(ratio_b_f32x16);
    __m512 contribution_a_f32x16 = _mm512_mul_ps(a_f32x16, log_ratio_a_f32x16);
    __m512 contribution_b_f32x16 = _mm512_mul_ps(b_f32x16, log_ratio_b_f32x16);
    __m512 contribution_f32x16 = _mm512_add_ps(contribution_a_f32x16, contribution_b_f32x16);
    sum_low_f64x8 = _mm512_add_pd(sum_low_f64x8, _mm512_cvtps_pd(_mm512_castps512_ps256(contribution_f32x16)));
    sum_high_f64x8 = _mm512_add_pd(sum_high_f64x8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(contribution_f32x16, 1)));
    if (n) goto nk_jensenshannon_f32_skylake_cycle;

    nk_f64_t sum = _mm512_reduce_add_pd(_mm512_add_pd(sum_low_f64x8, sum_high_f64x8)) * NUMKONG_F64_LN2_ / 2.0;
    *result = sum < 0 ? 0 : _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(sum)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_kullbackleibler_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512d sum_f64x8 = _mm512_setzero_pd();
    __m512d compensation_f64x8 = _mm512_setzero_pd();
    nk_f64_t epsilon = NUMKONG_F64_DIVISION_EPSILON;
    __m512d epsilon_f64x8 = _mm512_set1_pd(epsilon);
    __m512d a_f64x8, b_f64x8;

nk_kullbackleibler_f64_skylake_cycle:
    if (n < 8) {
        __mmask8 tail_m8 = (__mmask8)_bzhi_u32(0xFF, n);
        a_f64x8 = _mm512_maskz_loadu_pd(tail_m8, a);
        b_f64x8 = _mm512_maskz_loadu_pd(tail_m8, b);
        n = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a);
        b_f64x8 = _mm512_loadu_pd(b);
        a += 8, b += 8, n -= 8;
    }
    __m512d ratio_f64x8 = _mm512_div_pd(_mm512_max_pd(a_f64x8, epsilon_f64x8), _mm512_max_pd(b_f64x8, epsilon_f64x8));
    __m512d log_ratio_f64x8 = nk_log2_f64x8_skylake_(ratio_f64x8);
    __m512d contribution_f64x8 = _mm512_mul_pd(a_f64x8, log_ratio_f64x8);
    // Kahan compensated summation
    __m512d compensated_f64x8 = _mm512_sub_pd(contribution_f64x8, compensation_f64x8);
    __m512d tentative_f64x8 = _mm512_add_pd(sum_f64x8, compensated_f64x8);
    compensation_f64x8 = _mm512_sub_pd(_mm512_sub_pd(tentative_f64x8, sum_f64x8), compensated_f64x8);
    // Overflow leaves an infinite compensation, which turns the next corrected term NaN
    compensation_f64x8 = _mm512_maskz_mov_pd(
        _mm512_cmp_pd_mask(_mm512_sub_pd(compensation_f64x8, compensation_f64x8), _mm512_setzero_pd(), _CMP_EQ_OQ),
        compensation_f64x8);
    sum_f64x8 = tentative_f64x8;
    if (n) goto nk_kullbackleibler_f64_skylake_cycle;

    nk_f64_t log2_normalizer = NUMKONG_F64_LN2_;
    *result = _mm512_reduce_add_pd(_mm512_sub_pd(sum_f64x8, compensation_f64x8)) * log2_normalizer;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512d sum_f64x8 = _mm512_setzero_pd();
    __m512d compensation_f64x8 = _mm512_setzero_pd();
    nk_f64_t epsilon = NUMKONG_F64_DIVISION_EPSILON;
    __m512d epsilon_f64x8 = _mm512_set1_pd(epsilon);
    __m512d a_f64x8, b_f64x8;

nk_jensenshannon_f64_skylake_cycle:
    if (n < 8) {
        __mmask8 tail_m8 = (__mmask8)_bzhi_u32(0xFF, n);
        a_f64x8 = _mm512_maskz_loadu_pd(tail_m8, a);
        b_f64x8 = _mm512_maskz_loadu_pd(tail_m8, b);
        n = 0;
    }
    else {
        a_f64x8 = _mm512_loadu_pd(a);
        b_f64x8 = _mm512_loadu_pd(b);
        a += 8, b += 8, n -= 8;
    }
    __m512d mean_f64x8 = _mm512_mul_pd(_mm512_add_pd(a_f64x8, b_f64x8), _mm512_set1_pd(0.5));
    __m512d clamped_mean_f64x8 = _mm512_max_pd(mean_f64x8, epsilon_f64x8);
    __m512d ratio_a_f64x8 = _mm512_div_pd(_mm512_max_pd(a_f64x8, epsilon_f64x8), clamped_mean_f64x8);
    __m512d ratio_b_f64x8 = _mm512_div_pd(_mm512_max_pd(b_f64x8, epsilon_f64x8), clamped_mean_f64x8);
    __m512d log_ratio_a_f64x8 = nk_log2_f64x8_skylake_(ratio_a_f64x8);
    __m512d log_ratio_b_f64x8 = nk_log2_f64x8_skylake_(ratio_b_f64x8);
    __m512d contribution_a_f64x8 = _mm512_mul_pd(a_f64x8, log_ratio_a_f64x8);
    __m512d contribution_b_f64x8 = _mm512_mul_pd(b_f64x8, log_ratio_b_f64x8);
    // Kahan compensated summation for contribution a
    __m512d compensated_a_f64x8 = _mm512_sub_pd(contribution_a_f64x8, compensation_f64x8);
    __m512d tentative_a_f64x8 = _mm512_add_pd(sum_f64x8, compensated_a_f64x8);
    compensation_f64x8 = _mm512_sub_pd(_mm512_sub_pd(tentative_a_f64x8, sum_f64x8), compensated_a_f64x8);
    // Overflow leaves an infinite compensation, which turns the next corrected term NaN
    compensation_f64x8 = _mm512_maskz_mov_pd(
        _mm512_cmp_pd_mask(_mm512_sub_pd(compensation_f64x8, compensation_f64x8), _mm512_setzero_pd(), _CMP_EQ_OQ),
        compensation_f64x8);
    sum_f64x8 = tentative_a_f64x8;
    // Kahan compensated summation for contribution b
    __m512d compensated_b_f64x8 = _mm512_sub_pd(contribution_b_f64x8, compensation_f64x8);
    __m512d tentative_b_f64x8 = _mm512_add_pd(sum_f64x8, compensated_b_f64x8);
    compensation_f64x8 = _mm512_sub_pd(_mm512_sub_pd(tentative_b_f64x8, sum_f64x8), compensated_b_f64x8);
    // Overflow leaves an infinite compensation, which turns the next corrected term NaN
    compensation_f64x8 = _mm512_maskz_mov_pd(
        _mm512_cmp_pd_mask(_mm512_sub_pd(compensation_f64x8, compensation_f64x8), _mm512_setzero_pd(), _CMP_EQ_OQ),
        compensation_f64x8);
    sum_f64x8 = tentative_b_f64x8;
    if (n) goto nk_jensenshannon_f64_skylake_cycle;

    nk_f64_t log2_normalizer = NUMKONG_F64_LN2_;
    nk_f64_t sum = _mm512_reduce_add_pd(_mm512_sub_pd(sum_f64x8, compensation_f64x8));
    sum *= log2_normalizer / 2;
    *result = sum < 0 ? 0 : _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(sum)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_kullbackleibler_f16_skylake(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 sum_f32x16 = _mm512_setzero_ps();
    __m512 epsilon_f32x16 = _mm512_set1_ps(NUMKONG_F32_DIVISION_EPSILON);
    __m512 a_f32x16, b_f32x16;

nk_kullbackleibler_f16_skylake_cycle:
    if (n < 16) {
        __mmask16 tail_m16 = (__mmask16)_bzhi_u32(0xFFFF, n);
        a_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(tail_m16, a));
        b_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(tail_m16, b));
        n = 0;
    }
    else {
        a_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)a));
        b_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)b));
        a += 16, b += 16, n -= 16;
    }
    __m512 ratio_f32x16 = _mm512_div_ps(_mm512_max_ps(a_f32x16, epsilon_f32x16),
                                        _mm512_max_ps(b_f32x16, epsilon_f32x16));
    __m512 log_ratio_f32x16 = nk_log2_f32x16_skylake_(ratio_f32x16);
    __m512 contribution_f32x16 = _mm512_mul_ps(a_f32x16, log_ratio_f32x16);
    sum_f32x16 = _mm512_add_ps(sum_f32x16, contribution_f32x16);
    if (n) goto nk_kullbackleibler_f16_skylake_cycle;

    nk_f32_t log2_normalizer = NUMKONG_F32_LN2_;
    *result = _mm512_reduce_add_ps(sum_f32x16) * log2_normalizer;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f16_skylake(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m512 sum_a_f32x16 = _mm512_setzero_ps();
    __m512 sum_b_f32x16 = _mm512_setzero_ps();
    __m512 epsilon_f32x16 = _mm512_set1_ps(NUMKONG_F32_DIVISION_EPSILON);
    __m512 half_f32x16 = _mm512_set1_ps(0.5f);
    __m512 a_f32x16, b_f32x16;

nk_jensenshannon_f16_skylake_cycle:
    if (n < 16) {
        __mmask16 tail_m16 = (__mmask16)_bzhi_u32(0xFFFF, n);
        a_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(tail_m16, a));
        b_f32x16 = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(tail_m16, b));
        n = 0;
    }
    else {
        a_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)a));
        b_f32x16 = _mm512_cvtph_ps(_mm256_loadu_si256((__m256i const *)b));
        a += 16, b += 16, n -= 16;
    }
    __m512 mean_f32x16 = _mm512_mul_ps(_mm512_add_ps(a_f32x16, b_f32x16), half_f32x16);
    __m512 clamped_mean_f32x16 = _mm512_max_ps(mean_f32x16, epsilon_f32x16);
    __m512 ratio_a_f32x16 = _mm512_div_ps(_mm512_max_ps(a_f32x16, epsilon_f32x16), clamped_mean_f32x16);
    __m512 ratio_b_f32x16 = _mm512_div_ps(_mm512_max_ps(b_f32x16, epsilon_f32x16), clamped_mean_f32x16);
    __m512 log_ratio_a_f32x16 = nk_log2_f32x16_skylake_(ratio_a_f32x16);
    __m512 log_ratio_b_f32x16 = nk_log2_f32x16_skylake_(ratio_b_f32x16);
    sum_a_f32x16 = _mm512_fmadd_ps(a_f32x16, log_ratio_a_f32x16, sum_a_f32x16);
    sum_b_f32x16 = _mm512_fmadd_ps(b_f32x16, log_ratio_b_f32x16, sum_b_f32x16);
    if (n) goto nk_jensenshannon_f16_skylake_cycle;

    nk_f32_t log2_normalizer = NUMKONG_F32_LN2_;
    nk_f32_t sum = _mm512_reduce_add_ps(_mm512_add_ps(sum_a_f32x16, sum_b_f32x16));
    sum *= log2_normalizer / 2;
    *result = sum < 0 ? 0 : _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(sum)));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_PROBABILITY

#endif // NUMKONG_TARGET_SKYLAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SKYLAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_PROBABILITY_SKYLAKE_H
