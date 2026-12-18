/**
 *  @file include/numkong/curved/skylake.h
 *  @author Ash Vardanian
 *  @date August 29, 2024
 *  @brief SIMD-accelerated curved-space similarity for Skylake.
 *
 *  @sa c/numkong/curved.h
 *
 *  Implements f32 and f64 bilinear forms and Mahalanobis distance using AVX-512:
 *  - f32 inputs accumulate in f64 to avoid catastrophic cancellation
 *  - f64 inputs use Dot2 algorithm (Ogita-Rump-Oishi 2005) for error compensation
 */
#ifndef NUMKONG_CURVED_SKYLAKE_H
#define NUMKONG_CURVED_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/types.h"       // `nk_f64_t`
#include "numkong/dot/skylake.h" // `nk_dot2_f64x8_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_SKYLAKE // Kernels only: an empty pragma region would fail under -Werror
#if NUMKONG_FAMILY_CURVED
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

NUMKONG_API nk_status_t nk_bilinear_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                                nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    // Default case for arbitrary size `n`
    nk_size_t const tail_length = n % 8;
    nk_size_t const tail_start = n - tail_length;
    __m512d sum_f64x8 = _mm512_setzero_pd();
    __mmask8 const tail_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, tail_length);

    for (nk_size_t i = 0; i != n; ++i) {
        __m512d a_f64x8 = _mm512_set1_pd((nk_f64_t)a[i]);
        __m512d cb_j_f64x8 = _mm512_setzero_pd();
        __m256 b_f32x8, c_f32x8;
        nk_size_t j = 0;

    nk_bilinear_f32_skylake_cycle:
        if (j + 8 <= n) {
            b_f32x8 = _mm256_loadu_ps(b + j);
            c_f32x8 = _mm256_loadu_ps(c + i * n + j);
        }
        else {
            b_f32x8 = _mm256_maskz_loadu_ps(tail_m8, b + tail_start);
            c_f32x8 = _mm256_maskz_loadu_ps(tail_m8, c + i * n + tail_start);
        }
        cb_j_f64x8 = _mm512_fmadd_pd(_mm512_cvtps_pd(b_f32x8), _mm512_cvtps_pd(c_f32x8), cb_j_f64x8);
        j += 8;
        if (j < n) goto nk_bilinear_f32_skylake_cycle;
        sum_f64x8 = _mm512_fmadd_pd(a_f64x8, cb_j_f64x8, sum_f64x8);
    }

    *result = _mm512_reduce_add_pd(sum_f64x8);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_mahalanobis_f32_skylake(nk_f32_t const *a, nk_f32_t const *b, nk_f32_t const *c, nk_size_t n,
                                                   nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // We use f64 accumulators to prevent catastrophic cancellation.
    nk_size_t const tail_length = n % 8;
    nk_size_t const tail_start = n - tail_length;
    __m512d sum_f64x8 = _mm512_setzero_pd();
    __mmask8 const tail_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, tail_length);

    for (nk_size_t i = 0; i != n; ++i) {
        __m512d diff_i_f64x8 = _mm512_set1_pd((nk_f64_t)a[i] - (nk_f64_t)b[i]);
        __m512d cdiff_j_f64x8 = _mm512_setzero_pd();
        __m256 a_j_f32x8, b_j_f32x8, c_f32x8;
        nk_size_t j = 0;

        // The nested loop is cleaner to implement with a `goto` in this case:
    nk_mahalanobis_f32_skylake_cycle:
        if (j + 8 <= n) {
            a_j_f32x8 = _mm256_loadu_ps(a + j);
            b_j_f32x8 = _mm256_loadu_ps(b + j);
            c_f32x8 = _mm256_loadu_ps(c + i * n + j);
        }
        else {
            a_j_f32x8 = _mm256_maskz_loadu_ps(tail_m8, a + tail_start);
            b_j_f32x8 = _mm256_maskz_loadu_ps(tail_m8, b + tail_start);
            c_f32x8 = _mm256_maskz_loadu_ps(tail_m8, c + i * n + tail_start);
        }
        __m512d diff_j_f64x8 = _mm512_sub_pd(_mm512_cvtps_pd(a_j_f32x8), _mm512_cvtps_pd(b_j_f32x8));
        cdiff_j_f64x8 = _mm512_fmadd_pd(diff_j_f64x8, _mm512_cvtps_pd(c_f32x8), cdiff_j_f64x8);
        j += 8;
        if (j < n) goto nk_mahalanobis_f32_skylake_cycle;
        sum_f64x8 = _mm512_fmadd_pd(diff_i_f64x8, cdiff_j_f64x8, sum_f64x8);
    }

    nk_f64_t quadratic = _mm512_reduce_add_pd(sum_f64x8);
    *result = _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(quadratic < 0 ? 0 : quadratic)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_bilinear_f32c_skylake(nk_f32c_t const *a, nk_f32c_t const *b, nk_f32c_t const *c,
                                                 nk_size_t n, nk_f64c_t *results, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    // We take into account, that FMS is the same as FMA with a negative multiplier.
    // To multiply a floating-point value by -1, we can use the `XOR` instruction to flip the sign bit.
    // This way we can avoid the shuffling and the need for separate real and imaginary parts.
    // For the imaginary part of the product, we would need to swap the real and imaginary parts of
    // one of the vectors. We use f64 accumulators to prevent catastrophic cancellation.
    __m512i const sign_flip_i64x8 = _mm512_set_epi64(                                   //
        0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x0000000000000000, //
        0x8000000000000000, 0x0000000000000000, 0x8000000000000000, 0x0000000000000000  //
    );

    // Default case for arbitrary size `n`
    nk_size_t const tail_length = n % 4;
    nk_size_t const tail_start = n - tail_length;
    __mmask8 const tail_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, tail_length * 2);
    nk_f64_t sum_real = 0;
    nk_f64_t sum_imag = 0;

    for (nk_size_t i = 0; i != n; ++i) {
        nk_f64_t const a_i_real = (nk_f64_t)a[i].real;
        nk_f64_t const a_i_imag = (nk_f64_t)a[i].imag;
        __m512d cb_j_real_f64x8 = _mm512_setzero_pd();
        __m512d cb_j_imag_f64x8 = _mm512_setzero_pd();
        __m256 b_f32x8, c_f32x8;
        nk_size_t j = 0;

    nk_bilinear_f32c_skylake_cycle:
        if (j + 4 <= n) {
            b_f32x8 = _mm256_loadu_ps((nk_f32_t const *)(b + j));
            c_f32x8 = _mm256_loadu_ps((nk_f32_t const *)(c + i * n + j));
        }
        else {
            b_f32x8 = _mm256_maskz_loadu_ps(tail_m8, (nk_f32_t const *)(b + tail_start));
            c_f32x8 = _mm256_maskz_loadu_ps(tail_m8, (nk_f32_t const *)(c + i * n + tail_start));
        }
        __m512d b_f64x8 = _mm512_cvtps_pd(b_f32x8);
        __m512d c_f64x8 = _mm512_cvtps_pd(c_f32x8);
        // The real part of the product: b.real * c.real - b.imag * c.imag.
        // The subtraction will be performed later with a sign flip.
        cb_j_real_f64x8 = _mm512_fmadd_pd(c_f64x8, b_f64x8, cb_j_real_f64x8);
        // The imaginary part of the product: b.real * c.imag + b.imag * c.real.
        // Swap the imaginary and real parts of `c` before multiplication:
        c_f64x8 = _mm512_permute_pd(c_f64x8, 0x55); //? Same as 0b01010101. Swap adjacent entries within each pair
        cb_j_imag_f64x8 = _mm512_fmadd_pd(c_f64x8, b_f64x8, cb_j_imag_f64x8);
        j += 4;
        if (j < n) goto nk_bilinear_f32c_skylake_cycle;
        // Flip the sign bit in every second scalar before accumulation:
        cb_j_real_f64x8 = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(cb_j_real_f64x8), sign_flip_i64x8));
        // Horizontal sums are the expensive part of the computation:
        nk_f64_t const cb_j_real = _mm512_reduce_add_pd(cb_j_real_f64x8);
        nk_f64_t const cb_j_imag = _mm512_reduce_add_pd(cb_j_imag_f64x8);
        sum_real += a_i_real * cb_j_real - a_i_imag * cb_j_imag;
        sum_imag += a_i_real * cb_j_imag + a_i_imag * cb_j_real;
    }

    // Reduce horizontal sums:
    results->real = sum_real;
    results->imag = sum_imag;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_bilinear_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                                nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    // Default case for arbitrary size `n`
    // Using Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated summation.
    nk_size_t const tail_length = n % 8;
    nk_size_t const tail_start = n - tail_length;
    __m512d sum_f64x8 = _mm512_setzero_pd();
    __m512d compensation_f64x8 = _mm512_setzero_pd();
    __mmask8 const tail_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, tail_length);

    for (nk_size_t i = 0; i != n; ++i) {
        __m512d a_f64x8 = _mm512_set1_pd(a[i]);
        __m512d cb_j_f64x8 = _mm512_setzero_pd();
        __m512d inner_compensation_f64x8 = _mm512_setzero_pd();
        __m512d b_f64x8, c_f64x8;
        nk_size_t j = 0;

    nk_bilinear_f64_skylake_cycle:
        if (j + 8 <= n) {
            b_f64x8 = _mm512_loadu_pd(b + j);
            c_f64x8 = _mm512_loadu_pd(c + i * n + j);
        }
        else {
            b_f64x8 = _mm512_maskz_loadu_pd(tail_m8, b + tail_start);
            c_f64x8 = _mm512_maskz_loadu_pd(tail_m8, c + i * n + tail_start);
        }
        // Inner loop Dot2: accumulate cb_j = sum(b[j] * c[i,j])
        // TwoProd: product = b * c, product_error = fma(b, c, -product)
        {
            __m512d product_f64x8 = _mm512_mul_pd(b_f64x8, c_f64x8);
            __m512d product_error_f64x8 = _mm512_fmsub_pd(b_f64x8, c_f64x8, product_f64x8);
            // TwoSum: t = cb_j + product
            __m512d tentative_sum_f64x8 = _mm512_add_pd(cb_j_f64x8, product_f64x8);
            __m512d virtual_addend_f64x8 = _mm512_sub_pd(tentative_sum_f64x8, cb_j_f64x8);
            __m512d sum_error_f64x8 = _mm512_add_pd(
                _mm512_sub_pd(cb_j_f64x8, _mm512_sub_pd(tentative_sum_f64x8, virtual_addend_f64x8)),
                _mm512_sub_pd(product_f64x8, virtual_addend_f64x8));
            cb_j_f64x8 = tentative_sum_f64x8;
            inner_compensation_f64x8 = _mm512_add_pd(inner_compensation_f64x8,
                                                     _mm512_add_pd(sum_error_f64x8, product_error_f64x8));
        }
        j += 8;
        if (j < n) goto nk_bilinear_f64_skylake_cycle;

        // Combine inner sum with compensation before outer accumulation
        cb_j_f64x8 = _mm512_add_pd(cb_j_f64x8, inner_compensation_f64x8);

        // Outer loop Dot2: accumulate sum += a[i] * cb_j
        // TwoProd: product = a * cb_j, product_error = fma(a, cb_j, -product)
        {
            __m512d product_f64x8 = _mm512_mul_pd(a_f64x8, cb_j_f64x8);
            __m512d product_error_f64x8 = _mm512_fmsub_pd(a_f64x8, cb_j_f64x8, product_f64x8);
            // TwoSum: t = sum + product
            __m512d tentative_sum_f64x8 = _mm512_add_pd(sum_f64x8, product_f64x8);
            __m512d virtual_addend_f64x8 = _mm512_sub_pd(tentative_sum_f64x8, sum_f64x8);
            __m512d sum_error_f64x8 = _mm512_add_pd(
                _mm512_sub_pd(sum_f64x8, _mm512_sub_pd(tentative_sum_f64x8, virtual_addend_f64x8)),
                _mm512_sub_pd(product_f64x8, virtual_addend_f64x8));
            sum_f64x8 = tentative_sum_f64x8;
            compensation_f64x8 = _mm512_add_pd(compensation_f64x8, _mm512_add_pd(sum_error_f64x8, product_error_f64x8));
        }
    }

    *result = nk_f64_compensated_sum_(_mm512_reduce_add_pd(sum_f64x8), _mm512_reduce_add_pd(compensation_f64x8));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_mahalanobis_f64_skylake(nk_f64_t const *a, nk_f64_t const *b, nk_f64_t const *c, nk_size_t n,
                                                   nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Using Dot2 algorithm (Ogita-Rump-Oishi 2005) for compensated summation.
    nk_size_t const tail_length = n % 8;
    nk_size_t const tail_start = n - tail_length;
    __mmask8 const tail_m8 = (__mmask8)_bzhi_u32(0xFFFFFFFF, tail_length);
    __m512d sum_f64x8 = _mm512_setzero_pd();
    __m512d compensation_f64x8 = _mm512_setzero_pd();

    for (nk_size_t i = 0; i != n; ++i) {
        __m512d diff_i_f64x8 = _mm512_set1_pd(a[i] - b[i]);
        __m512d cdiff_j_f64x8 = _mm512_setzero_pd();
        __m512d inner_compensation_f64x8 = _mm512_setzero_pd();
        __m512d a_j_f64x8, b_j_f64x8, diff_j_f64x8, c_f64x8;
        nk_size_t j = 0;

        // The nested loop is cleaner to implement with a `goto` in this case:
    nk_mahalanobis_f64_skylake_cycle:
        if (j + 8 <= n) {
            a_j_f64x8 = _mm512_loadu_pd(a + j);
            b_j_f64x8 = _mm512_loadu_pd(b + j);
            c_f64x8 = _mm512_loadu_pd(c + i * n + j);
        }
        else {
            a_j_f64x8 = _mm512_maskz_loadu_pd(tail_m8, a + tail_start);
            b_j_f64x8 = _mm512_maskz_loadu_pd(tail_m8, b + tail_start);
            c_f64x8 = _mm512_maskz_loadu_pd(tail_m8, c + i * n + tail_start);
        }
        diff_j_f64x8 = _mm512_sub_pd(a_j_f64x8, b_j_f64x8);

        // Inner loop Dot2: accumulate cdiff_j = sum(diff_j * c[i,j])
        // TwoProd: product = diff_j * c, product_error = fma(diff_j, c, -product)
        {
            __m512d product_f64x8 = _mm512_mul_pd(diff_j_f64x8, c_f64x8);
            __m512d product_error_f64x8 = _mm512_fmsub_pd(diff_j_f64x8, c_f64x8, product_f64x8);
            // TwoSum: t = cdiff_j + product
            __m512d tentative_sum_f64x8 = _mm512_add_pd(cdiff_j_f64x8, product_f64x8);
            __m512d virtual_addend_f64x8 = _mm512_sub_pd(tentative_sum_f64x8, cdiff_j_f64x8);
            __m512d sum_error_f64x8 = _mm512_add_pd(
                _mm512_sub_pd(cdiff_j_f64x8, _mm512_sub_pd(tentative_sum_f64x8, virtual_addend_f64x8)),
                _mm512_sub_pd(product_f64x8, virtual_addend_f64x8));
            cdiff_j_f64x8 = tentative_sum_f64x8;
            inner_compensation_f64x8 = _mm512_add_pd(inner_compensation_f64x8,
                                                     _mm512_add_pd(sum_error_f64x8, product_error_f64x8));
        }
        j += 8;
        if (j < n) goto nk_mahalanobis_f64_skylake_cycle;

        // Combine inner sum with compensation before outer accumulation
        cdiff_j_f64x8 = _mm512_add_pd(cdiff_j_f64x8, inner_compensation_f64x8);

        // Outer loop Dot2: accumulate sum += diff_i * cdiff_j
        // TwoProd: product = diff_i * cdiff_j, product_error = fma(diff_i, cdiff_j, -product)
        {
            __m512d product_f64x8 = _mm512_mul_pd(diff_i_f64x8, cdiff_j_f64x8);
            __m512d product_error_f64x8 = _mm512_fmsub_pd(diff_i_f64x8, cdiff_j_f64x8, product_f64x8);
            // TwoSum: t = sum + product
            __m512d tentative_sum_f64x8 = _mm512_add_pd(sum_f64x8, product_f64x8);
            __m512d virtual_addend_f64x8 = _mm512_sub_pd(tentative_sum_f64x8, sum_f64x8);
            __m512d sum_error_f64x8 = _mm512_add_pd(
                _mm512_sub_pd(sum_f64x8, _mm512_sub_pd(tentative_sum_f64x8, virtual_addend_f64x8)),
                _mm512_sub_pd(product_f64x8, virtual_addend_f64x8));
            sum_f64x8 = tentative_sum_f64x8;
            compensation_f64x8 = _mm512_add_pd(compensation_f64x8, _mm512_add_pd(sum_error_f64x8, product_error_f64x8));
        }
    }

    nk_f64_t quadratic = nk_f64_compensated_sum_(_mm512_reduce_add_pd(sum_f64x8),
                                                 _mm512_reduce_add_pd(compensation_f64x8));
    *result = _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(quadratic < 0 ? 0 : quadratic)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_bilinear_f64c_skylake(nk_f64c_t const *a, nk_f64c_t const *b, nk_f64c_t const *c,
                                                 nk_size_t n, nk_f64c_t *results, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64C) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    __m512d const signs_f64x8 = _mm512_maskz_mov_pd(0xAA, _mm512_set1_pd(-0.0));
    __m512d real_f64x8 = _mm512_setzero_pd(), imag_f64x8 = _mm512_setzero_pd();
    __m512d real_error_f64x8 = _mm512_setzero_pd(), imag_error_f64x8 = _mm512_setzero_pd();
    for (nk_size_t i = 0; i < n; ++i) {
        __m512d row_real_f64x8 = _mm512_setzero_pd(), row_imag_f64x8 = _mm512_setzero_pd();
        __m512d row_real_error_f64x8 = _mm512_setzero_pd(), row_imag_error_f64x8 = _mm512_setzero_pd();
        for (nk_size_t j = 0; j < n; j += 4) {
            __mmask8 const active_m8 = n - j >= 4 ? 0xFF : (__mmask8)_bzhi_u32(0xFF, (unsigned)(n - j) * 2);
            __m512d const b_f64x8 = _mm512_maskz_loadu_pd(active_m8, b + j);
            __m512d const c_f64x8 = _mm512_maskz_loadu_pd(active_m8, c + i * n + j);
            nk_dot2_f64x8_skylake_(&row_real_f64x8, &row_real_error_f64x8, c_f64x8, b_f64x8);
            nk_dot2_f64x8_skylake_(&row_imag_f64x8, &row_imag_error_f64x8, _mm512_permute_pd(c_f64x8, 0x55), b_f64x8);
        }
        // Odd lanes hold the imaginary products subtracted from the real part.
        row_real_f64x8 = _mm512_xor_pd(row_real_f64x8, signs_f64x8);
        row_real_error_f64x8 = _mm512_xor_pd(row_real_error_f64x8, signs_f64x8);
        __m512d const a_real_f64x8 = _mm512_set1_pd(a[i].real), a_imag_f64x8 = _mm512_set1_pd(a[i].imag);
        nk_dot2_f64x8_skylake_(&real_f64x8, &real_error_f64x8, a_real_f64x8, row_real_f64x8);
        nk_dot2_f64x8_skylake_(&real_f64x8, &real_error_f64x8, _mm512_set1_pd(-a[i].imag), row_imag_f64x8);
        nk_dot2_f64x8_skylake_(&imag_f64x8, &imag_error_f64x8, a_real_f64x8, row_imag_f64x8);
        nk_dot2_f64x8_skylake_(&imag_f64x8, &imag_error_f64x8, a_imag_f64x8, row_real_f64x8);
        real_error_f64x8 = _mm512_fmadd_pd(a_real_f64x8, row_real_error_f64x8, real_error_f64x8);
        real_error_f64x8 = _mm512_fnmadd_pd(a_imag_f64x8, row_imag_error_f64x8, real_error_f64x8);
        imag_error_f64x8 = _mm512_fmadd_pd(a_real_f64x8, row_imag_error_f64x8, imag_error_f64x8);
        imag_error_f64x8 = _mm512_fmadd_pd(a_imag_f64x8, row_real_error_f64x8, imag_error_f64x8);
    }
    results->real = nk_dot_stable_sum_f64x8_skylake_(real_f64x8, real_error_f64x8);
    results->imag = nk_dot_stable_sum_f64x8_skylake_(imag_f64x8, imag_error_f64x8);
    return nk_success_k;
}

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_CURVED
#endif // NUMKONG_TARGET_SKYLAKE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SKYLAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_CURVED_SKYLAKE_H
