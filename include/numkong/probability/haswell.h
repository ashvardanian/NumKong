/**
 *  @file include/numkong/probability/haswell.h
 *  @author Ash Vardanian
 *  @date October 20, 2023
 *  @brief Haswell-accelerated probability distribution similarity measures.
 *
 *  @sa c/numkong/probability.h
 */
#ifndef NUMKONG_PROBABILITY_HASWELL_H
#define NUMKONG_PROBABILITY_HASWELL_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/types.h"              // `nk_f64_t`
#include "numkong/reduce/haswell.h"     // `nk_reduce_add_f32x8_haswell_`, `nk_reduce_add_f64x4_haswell_`
#include "numkong/cast/haswell.h"       // `nk_partial_load_f16x8_to_f32x8_haswell_`, `nk_partial_load_b64x4_haswell_`
#include "numkong/probability/serial.h" // `NUMKONG_F32_DIVISION_EPSILON`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2")
#endif

NUMKONG_INLINE __m256 nk_log2_f32x8_haswell_(__m256 x) {
    // Extracting the exponent
    __m256i bits_i32x8 = _mm256_castps_si256(x);
    __m256i exponent_i32x8 = _mm256_srli_epi32(_mm256_and_si256(bits_i32x8, _mm256_set1_epi32(0x7F800000)), 23);
    exponent_i32x8 = _mm256_sub_epi32(exponent_i32x8, _mm256_set1_epi32(127)); // removing the bias
    __m256 exponent_f32x8 = _mm256_cvtepi32_ps(exponent_i32x8);

    // Extracting the mantissa ∈ [1, 2)
    __m256 mantissa_f32x8 = _mm256_castsi256_ps(
        _mm256_or_si256(_mm256_and_si256(bits_i32x8, _mm256_set1_epi32(0x007FFFFF)), _mm256_set1_epi32(0x3F800000)));

    // Compute log2(m) using the s-series: s = (m-1)/(m+1), s ∈ [0, 1/3] for m ∈ [1, 2)
    // log2(m) = (2/ln2) × s × (1 + s²/3 + s⁴/5 + s⁶/7 + s⁸/9)
    __m256 one_f32x8 = _mm256_set1_ps(1.0f);
    __m256 s_f32x8 = _mm256_div_ps(_mm256_sub_ps(mantissa_f32x8, one_f32x8), _mm256_add_ps(mantissa_f32x8, one_f32x8));
    __m256 s2_f32x8 = _mm256_mul_ps(s_f32x8, s_f32x8);
    __m256 series_f32x8 = _mm256_set1_ps(0.111111111f);                                   // 1/9
    series_f32x8 = _mm256_fmadd_ps(series_f32x8, s2_f32x8, _mm256_set1_ps(0.142857143f)); // 1/7
    series_f32x8 = _mm256_fmadd_ps(series_f32x8, s2_f32x8, _mm256_set1_ps(0.2f));         // 1/5
    series_f32x8 = _mm256_fmadd_ps(series_f32x8, s2_f32x8, _mm256_set1_ps(0.333333333f)); // 1/3
    series_f32x8 = _mm256_fmadd_ps(series_f32x8, s2_f32x8, one_f32x8);                    // 1
    __m256 log2m_f32x8 = _mm256_mul_ps(_mm256_set1_ps(2.885390081777927f), _mm256_mul_ps(s_f32x8, series_f32x8));
    return _mm256_add_ps(log2m_f32x8, exponent_f32x8);
}

NUMKONG_INLINE __m256d nk_log2_f64x4_haswell_(__m256d x) {
    // Extract exponent via integer shift: (bits >> 52) - 1023
    __m256i bits_i64x4 = _mm256_castpd_si256(x);
    __m256i exponent_i64x4 = _mm256_srli_epi64(bits_i64x4, 52);
    // AVX2 has no _mm256_cvtepi64_pd, so extract lanes and convert
    nk_f64_t exp0 = (nk_f64_t)((nk_i64_t)_mm256_extract_epi64(exponent_i64x4, 0) - 1023);
    nk_f64_t exp1 = (nk_f64_t)((nk_i64_t)_mm256_extract_epi64(exponent_i64x4, 1) - 1023);
    nk_f64_t exp2 = (nk_f64_t)((nk_i64_t)_mm256_extract_epi64(exponent_i64x4, 2) - 1023);
    nk_f64_t exp3 = (nk_f64_t)((nk_i64_t)_mm256_extract_epi64(exponent_i64x4, 3) - 1023);
    __m256d exponent_f64x4 = _mm256_set_pd(exp3, exp2, exp1, exp0);

    // Extract mantissa: clear exponent bits, set exponent to 1023 (= 1.0 bias)
    __m256i mantissa_mask_i64x4 = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
    __m256i bias_i64x4 = _mm256_set1_epi64x(0x3FF0000000000000LL);
    __m256d mantissa_f64x4 = _mm256_castsi256_pd(
        _mm256_or_si256(_mm256_and_si256(bits_i64x4, mantissa_mask_i64x4), bias_i64x4));

    // s-series: s = (m-1)/(m+1), log2(m) = 2*s*P(s²) * log2(e)
    __m256d one_f64x4 = _mm256_set1_pd(1.0);
    __m256d s_f64x4 = _mm256_div_pd(_mm256_sub_pd(mantissa_f64x4, one_f64x4), _mm256_add_pd(mantissa_f64x4, one_f64x4));
    __m256d s2_f64x4 = _mm256_mul_pd(s_f64x4, s_f64x4);

    // 14-term Horner: P(s²) = 1 + s²/3 + s⁴/5 + ... + s²⁶/27
    __m256d poly_f64x4 = _mm256_set1_pd(1.0 / 27.0);
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 25.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 23.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 21.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 19.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 17.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 15.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 13.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 11.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 9.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 7.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 5.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0 / 3.0));
    poly_f64x4 = _mm256_fmadd_pd(s2_f64x4, poly_f64x4, _mm256_set1_pd(1.0));

    __m256d two_f64x4 = _mm256_set1_pd(2.0);
    __m256d ln_m_f64x4 = _mm256_mul_pd(_mm256_mul_pd(two_f64x4, s_f64x4), poly_f64x4);
    __m256d log2e_f64x4 = _mm256_set1_pd(NUMKONG_F64_LOG2E_);
    __m256d log2_m_f64x4 = _mm256_mul_pd(ln_m_f64x4, log2e_f64x4);

    return _mm256_add_pd(exponent_f64x4, log2_m_f64x4);
}

#if NUMKONG_TARGET_HASWELL
#if NUMKONG_FAMILY_PROBABILITY

NUMKONG_API nk_status_t nk_kullbackleibler_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                       nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 sum_f32x8 = _mm256_setzero_ps();
    nk_f32_t epsilon = NUMKONG_F32_DIVISION_EPSILON;
    __m256 epsilon_f32x8 = _mm256_set1_ps(epsilon);
    __m256 a_f32x8, b_f32x8;

nk_kullbackleibler_f16_haswell_cycle:
    if (n < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_f16x8_to_f32x8_haswell_(a, &a_vec, n);
        nk_partial_load_f16x8_to_f32x8_haswell_(b, &b_vec, n);
        a_f32x8 = a_vec.ymm_ps;
        b_f32x8 = b_vec.ymm_ps;
        n = 0;
    }
    else {
        a_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)a));
        b_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)b));
        n -= 8, a += 8, b += 8;
    }
    __m256 ratio_f32x8 = _mm256_div_ps(_mm256_max_ps(a_f32x8, epsilon_f32x8), _mm256_max_ps(b_f32x8, epsilon_f32x8));
    __m256 log_ratio_f32x8 = nk_log2_f32x8_haswell_(ratio_f32x8);
    __m256 contribution_f32x8 = _mm256_mul_ps(a_f32x8, log_ratio_f32x8);
    sum_f32x8 = _mm256_add_ps(sum_f32x8, contribution_f32x8);
    if (n) goto nk_kullbackleibler_f16_haswell_cycle;

    nk_f32_t log2_normalizer = NUMKONG_F32_LN2_;
    nk_f32_t sum = nk_reduce_add_f32x8_haswell_(sum_f32x8);
    sum *= log2_normalizer;
    *result = sum;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t epsilon = NUMKONG_F32_DIVISION_EPSILON;
    __m256 epsilon_f32x8 = _mm256_set1_ps(epsilon);
    __m256 sum_f32x8 = _mm256_setzero_ps();
    __m256 a_f32x8, b_f32x8;

nk_jensenshannon_f16_haswell_cycle:
    if (n < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_f16x8_to_f32x8_haswell_(a, &a_vec, n);
        nk_partial_load_f16x8_to_f32x8_haswell_(b, &b_vec, n);
        a_f32x8 = a_vec.ymm_ps;
        b_f32x8 = b_vec.ymm_ps;
        n = 0;
    }
    else {
        a_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)a));
        b_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)b));
        n -= 8, a += 8, b += 8;
    }
    __m256 mean_f32x8 = _mm256_mul_ps(_mm256_add_ps(a_f32x8, b_f32x8), _mm256_set1_ps(0.5f)); // M = (P + Q) / 2
    __m256 ratio_a_f32x8 = _mm256_div_ps(_mm256_max_ps(a_f32x8, epsilon_f32x8),
                                         _mm256_max_ps(mean_f32x8, epsilon_f32x8));
    __m256 ratio_b_f32x8 = _mm256_div_ps(_mm256_max_ps(b_f32x8, epsilon_f32x8),
                                         _mm256_max_ps(mean_f32x8, epsilon_f32x8));
    __m256 log_ratio_a_f32x8 = nk_log2_f32x8_haswell_(ratio_a_f32x8);
    __m256 log_ratio_b_f32x8 = nk_log2_f32x8_haswell_(ratio_b_f32x8);
    __m256 contribution_a_f32x8 = _mm256_mul_ps(a_f32x8, log_ratio_a_f32x8);
    __m256 contribution_b_f32x8 = _mm256_mul_ps(b_f32x8, log_ratio_b_f32x8);
    sum_f32x8 = _mm256_add_ps(sum_f32x8, contribution_a_f32x8);
    sum_f32x8 = _mm256_add_ps(sum_f32x8, contribution_b_f32x8);
    if (n) goto nk_jensenshannon_f16_haswell_cycle;

    nk_f32_t log2_normalizer = NUMKONG_F32_LN2_;
    nk_f32_t sum = nk_reduce_add_f32x8_haswell_(sum_f32x8);
    sum *= log2_normalizer / 2;
    *result = sum < 0 ? 0 : _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(sum)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_kullbackleibler_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 epsilon_f32x8 = _mm256_set1_ps(NUMKONG_F32_DIVISION_EPSILON);
    __m256d sum_low_f64x4 = _mm256_setzero_pd(), sum_high_f64x4 = _mm256_setzero_pd();
    __m256 a_f32x8, b_f32x8;

nk_kullbackleibler_f32_haswell_cycle:
    if (n < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b32x8_haswell_(a, &a_vec, n);
        nk_partial_load_b32x8_haswell_(b, &b_vec, n);
        a_f32x8 = a_vec.ymm_ps;
        b_f32x8 = b_vec.ymm_ps;
        n = 0;
    }
    else {
        a_f32x8 = _mm256_loadu_ps(a);
        b_f32x8 = _mm256_loadu_ps(b);
        n -= 8, a += 8, b += 8;
    }
    __m256 ratio_f32x8 = _mm256_div_ps(_mm256_max_ps(a_f32x8, epsilon_f32x8), _mm256_max_ps(b_f32x8, epsilon_f32x8));
    __m256 contribution_f32x8 = _mm256_mul_ps(a_f32x8, nk_log2_f32x8_haswell_(ratio_f32x8));
    sum_low_f64x4 = _mm256_add_pd(sum_low_f64x4, _mm256_cvtps_pd(_mm256_castps256_ps128(contribution_f32x8)));
    sum_high_f64x4 = _mm256_add_pd(sum_high_f64x4, _mm256_cvtps_pd(_mm256_extractf128_ps(contribution_f32x8, 1)));
    if (n) goto nk_kullbackleibler_f32_haswell_cycle;

    *result = nk_reduce_add_f64x4_haswell_(_mm256_add_pd(sum_low_f64x4, sum_high_f64x4)) * NUMKONG_F64_LN2_;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 epsilon_f32x8 = _mm256_set1_ps(NUMKONG_F32_DIVISION_EPSILON);
    __m256d sum_low_f64x4 = _mm256_setzero_pd(), sum_high_f64x4 = _mm256_setzero_pd();
    __m256 a_f32x8, b_f32x8;

nk_jensenshannon_f32_haswell_cycle:
    if (n < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b32x8_haswell_(a, &a_vec, n);
        nk_partial_load_b32x8_haswell_(b, &b_vec, n);
        a_f32x8 = a_vec.ymm_ps;
        b_f32x8 = b_vec.ymm_ps;
        n = 0;
    }
    else {
        a_f32x8 = _mm256_loadu_ps(a);
        b_f32x8 = _mm256_loadu_ps(b);
        n -= 8, a += 8, b += 8;
    }
    __m256 mean_f32x8 = _mm256_max_ps(_mm256_mul_ps(_mm256_add_ps(a_f32x8, b_f32x8), _mm256_set1_ps(0.5f)),
                                      epsilon_f32x8);
    __m256 ratio_a_f32x8 = _mm256_div_ps(_mm256_max_ps(a_f32x8, epsilon_f32x8), mean_f32x8);
    __m256 ratio_b_f32x8 = _mm256_div_ps(_mm256_max_ps(b_f32x8, epsilon_f32x8), mean_f32x8);
    __m256 contribution_a_f32x8 = _mm256_mul_ps(a_f32x8, nk_log2_f32x8_haswell_(ratio_a_f32x8));
    __m256 contribution_b_f32x8 = _mm256_mul_ps(b_f32x8, nk_log2_f32x8_haswell_(ratio_b_f32x8));
    __m256 contribution_f32x8 = _mm256_add_ps(contribution_a_f32x8, contribution_b_f32x8);
    sum_low_f64x4 = _mm256_add_pd(sum_low_f64x4, _mm256_cvtps_pd(_mm256_castps256_ps128(contribution_f32x8)));
    sum_high_f64x4 = _mm256_add_pd(sum_high_f64x4, _mm256_cvtps_pd(_mm256_extractf128_ps(contribution_f32x8, 1)));
    if (n) goto nk_jensenshannon_f32_haswell_cycle;

    nk_f64_t sum = nk_reduce_add_f64x4_haswell_(_mm256_add_pd(sum_low_f64x4, sum_high_f64x4)) * NUMKONG_F64_LN2_ / 2;
    *result = sum < 0 ? 0 : _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(sum)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_kullbackleibler_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                       nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t epsilon = NUMKONG_F64_DIVISION_EPSILON;
    __m256d epsilon_f64x4 = _mm256_set1_pd(epsilon);
    __m256d sum_f64x4 = _mm256_setzero_pd();
    __m256d compensation_f64x4 = _mm256_setzero_pd();
    __m256d a_f64x4, b_f64x4;

nk_kullbackleibler_f64_haswell_cycle:
    if (n < 4) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b64x4_haswell_(a, &a_vec, n);
        nk_partial_load_b64x4_haswell_(b, &b_vec, n);
        a_f64x4 = a_vec.ymm_pd;
        b_f64x4 = b_vec.ymm_pd;
        n = 0;
    }
    else {
        a_f64x4 = _mm256_loadu_pd(a);
        b_f64x4 = _mm256_loadu_pd(b);
        n -= 4, a += 4, b += 4;
    }
    __m256d ratio_f64x4 = _mm256_div_pd(_mm256_max_pd(a_f64x4, epsilon_f64x4), _mm256_max_pd(b_f64x4, epsilon_f64x4));
    __m256d log_ratio_f64x4 = nk_log2_f64x4_haswell_(ratio_f64x4);
    __m256d contribution_f64x4 = _mm256_mul_pd(a_f64x4, log_ratio_f64x4);
    // Kahan compensated summation
    __m256d compensated_f64x4 = _mm256_sub_pd(contribution_f64x4, compensation_f64x4);
    __m256d tentative_f64x4 = _mm256_add_pd(sum_f64x4, compensated_f64x4);
    compensation_f64x4 = _mm256_sub_pd(_mm256_sub_pd(tentative_f64x4, sum_f64x4), compensated_f64x4);
    // Overflow leaves an infinite compensation, which turns the next corrected term NaN
    compensation_f64x4 = _mm256_and_pd(
        compensation_f64x4,
        _mm256_cmp_pd(_mm256_sub_pd(compensation_f64x4, compensation_f64x4), _mm256_setzero_pd(), _CMP_EQ_OQ));
    sum_f64x4 = tentative_f64x4;
    if (n) goto nk_kullbackleibler_f64_haswell_cycle;

    nk_f64_t log2_normalizer = NUMKONG_F64_LN2_;
    *result = nk_reduce_add_f64x4_haswell_(sum_f64x4) * log2_normalizer;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_jensenshannon_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                     nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t epsilon = NUMKONG_F64_DIVISION_EPSILON;
    __m256d epsilon_f64x4 = _mm256_set1_pd(epsilon);
    __m256d sum_f64x4 = _mm256_setzero_pd();
    __m256d compensation_f64x4 = _mm256_setzero_pd();
    __m256d a_f64x4, b_f64x4;

nk_jensenshannon_f64_haswell_cycle:
    if (n < 4) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b64x4_haswell_(a, &a_vec, n);
        nk_partial_load_b64x4_haswell_(b, &b_vec, n);
        a_f64x4 = a_vec.ymm_pd;
        b_f64x4 = b_vec.ymm_pd;
        n = 0;
    }
    else {
        a_f64x4 = _mm256_loadu_pd(a);
        b_f64x4 = _mm256_loadu_pd(b);
        n -= 4, a += 4, b += 4;
    }
    __m256d mean_f64x4 = _mm256_mul_pd(_mm256_add_pd(a_f64x4, b_f64x4), _mm256_set1_pd(0.5));
    __m256d ratio_a_f64x4 = _mm256_div_pd(_mm256_max_pd(a_f64x4, epsilon_f64x4),
                                          _mm256_max_pd(mean_f64x4, epsilon_f64x4));
    __m256d ratio_b_f64x4 = _mm256_div_pd(_mm256_max_pd(b_f64x4, epsilon_f64x4),
                                          _mm256_max_pd(mean_f64x4, epsilon_f64x4));
    __m256d log_ratio_a_f64x4 = nk_log2_f64x4_haswell_(ratio_a_f64x4);
    __m256d log_ratio_b_f64x4 = nk_log2_f64x4_haswell_(ratio_b_f64x4);
    __m256d contribution_a_f64x4 = _mm256_mul_pd(a_f64x4, log_ratio_a_f64x4);
    __m256d contribution_b_f64x4 = _mm256_mul_pd(b_f64x4, log_ratio_b_f64x4);
    // Kahan compensated summation for contribution a
    __m256d compensated_a_f64x4 = _mm256_sub_pd(contribution_a_f64x4, compensation_f64x4);
    __m256d tentative_a_f64x4 = _mm256_add_pd(sum_f64x4, compensated_a_f64x4);
    compensation_f64x4 = _mm256_sub_pd(_mm256_sub_pd(tentative_a_f64x4, sum_f64x4), compensated_a_f64x4);
    // Overflow leaves an infinite compensation, which turns the next corrected term NaN
    compensation_f64x4 = _mm256_and_pd(
        compensation_f64x4,
        _mm256_cmp_pd(_mm256_sub_pd(compensation_f64x4, compensation_f64x4), _mm256_setzero_pd(), _CMP_EQ_OQ));
    sum_f64x4 = tentative_a_f64x4;
    // Kahan compensated summation for contribution b
    __m256d compensated_b_f64x4 = _mm256_sub_pd(contribution_b_f64x4, compensation_f64x4);
    __m256d tentative_b_f64x4 = _mm256_add_pd(sum_f64x4, compensated_b_f64x4);
    compensation_f64x4 = _mm256_sub_pd(_mm256_sub_pd(tentative_b_f64x4, sum_f64x4), compensated_b_f64x4);
    // Overflow leaves an infinite compensation, which turns the next corrected term NaN
    compensation_f64x4 = _mm256_and_pd(
        compensation_f64x4,
        _mm256_cmp_pd(_mm256_sub_pd(compensation_f64x4, compensation_f64x4), _mm256_setzero_pd(), _CMP_EQ_OQ));
    sum_f64x4 = tentative_b_f64x4;
    if (n) goto nk_jensenshannon_f64_haswell_cycle;

    nk_f64_t log2_normalizer = NUMKONG_F64_LN2_;
    nk_f64_t sum = nk_reduce_add_f64x4_haswell_(sum_f64x4);
    sum *= log2_normalizer / 2;
    *result = sum < 0 ? 0 : _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(sum)));
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_PROBABILITY

#endif // NUMKONG_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_PROBABILITY_HASWELL_H
