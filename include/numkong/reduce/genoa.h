/**
 *  @file include/numkong/reduce/genoa.h
 *  @author Ash Vardanian
 *  @date February 12, 2026
 *  @brief AVX-512 BF16 implementations for the redesigned reduction API, moments.
 *
 *  @sa c/numkong/reduce.h
 *
 *  @section bf16_moments BF16 Moments
 *
 *  <tt>_mm512_dpbf16_ps(accumulator, a, b)</tt>, VDPBF16PS, computes paired bf16 to f32 dot products,
 *  packing 32 bf16 values into 16 f32 accumulators per instruction:
 *
 *  @code{.c}
 *  accumulator[i] += bf16_to_f32(a[2i]) * bf16_to_f32(b[2i]) + bf16_to_f32(a[2i+1]) * bf16_to_f32(b[2i+1]);
 *  @endcode
 *
 *  - For sum: use the ones vector, bf16 1.0 = 0x3F80.
 *  - For sumsq: take the dot product of data with itself.
 */
#ifndef NUMKONG_REDUCE_GENOA_H
#define NUMKONG_REDUCE_GENOA_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_GENOA_

#include "numkong/reduce/serial.h"
#include "numkong/cast/icelake.h"   // `nk_e4m3x32_to_bf16x32_icelake_` etc.
#include "numkong/reduce/skylake.h" // `nk_reduce_add_f32x16_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512bf16", "f16c", "fma", "bmi", "bmi2")
#endif

/** Adds 32 BF16 lanes to the moments, summing lanes of 2^64 and up scaled by 2^-64. */
NUMKONG_INLINE void nk_reduce_moments_split_bf16x32_genoa_( //
    __m512i data_i16x32, __m512 *sum_low_f32x16_ptr,        //
    __m512 *sum_high_f32x16_ptr, __m512 *sumsq_f32x16_ptr) {
    // The split keeps mixed-sign partial sums within F32; scaling by the multiplier keeps Inf and NaN intact.
    __m512bh const ones_bf16x32 = nk_m512bh_from_m512i_(_mm512_set1_epi16(0x3F80));
    __m512bh const high_scale_bf16x32 = nk_m512bh_from_m512i_(_mm512_set1_epi16(0x1F80));
    __m512i const magnitude_i16x32 = _mm512_and_si512(data_i16x32, _mm512_set1_epi16(0x7FFF));
    __mmask32 const high_m32 = _mm512_cmpge_epu16_mask(magnitude_i16x32, _mm512_set1_epi16(0x5F80));
    __m512bh const low_bf16x32 = nk_m512bh_from_m512i_(_mm512_maskz_mov_epi16((__mmask32)~high_m32, data_i16x32));
    __m512bh const high_bf16x32 = nk_m512bh_from_m512i_(_mm512_maskz_mov_epi16(high_m32, data_i16x32));
    __m512bh const data_bf16x32 = nk_m512bh_from_m512i_(data_i16x32);
    *sum_low_f32x16_ptr = _mm512_dpbf16_ps(*sum_low_f32x16_ptr, low_bf16x32, ones_bf16x32);
    *sum_high_f32x16_ptr = _mm512_dpbf16_ps(*sum_high_f32x16_ptr, high_bf16x32, high_scale_bf16x32);
    *sumsq_f32x16_ptr = _mm512_dpbf16_ps(*sumsq_f32x16_ptr, data_bf16x32, data_bf16x32);
}

NUMKONG_INLINE void nk_reduce_moments_contiguous_bf16_genoa_( //
    nk_bf16_t const *data_ptr, nk_size_t count,               //
    nk_f32_t *sum_low_ptr, nk_f32_t *sum_high_ptr, nk_f32_t *sumsq_ptr) {

    __m512 sum_low_f32x16 = _mm512_setzero_ps(), sum_high_f32x16 = _mm512_setzero_ps();
    __m512 sumsq_f32x16 = _mm512_setzero_ps();
    nk_size_t idx = 0;

    for (; idx + 32 <= count; idx += 32)
        nk_reduce_moments_split_bf16x32_genoa_(_mm512_loadu_si512(data_ptr + idx), &sum_low_f32x16, &sum_high_f32x16,
                                               &sumsq_f32x16);

    // Tail: masked load for remaining elements (< 32)
    nk_size_t remaining = count - idx;
    if (remaining > 0) {
        __mmask32 tail_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)remaining);
        nk_reduce_moments_split_bf16x32_genoa_(_mm512_maskz_loadu_epi16(tail_m32, data_ptr + idx), &sum_low_f32x16,
                                               &sum_high_f32x16, &sumsq_f32x16);
    }

    *sum_low_ptr = nk_reduce_add_f32x16_skylake_(sum_low_f32x16);
    *sum_high_ptr = nk_reduce_add_f32x16_skylake_(sum_high_f32x16);
    *sumsq_ptr = nk_reduce_add_f32x16_skylake_(sumsq_f32x16);
}

/** Sums and squares @p count BF16 values @p stride apart, in chunks the accumulators hold. */
NUMKONG_INLINE void nk_reduce_moments_chunked_bf16_genoa_(        //
    nk_bf16_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_size_t stride_elements = stride / sizeof(nk_bf16_t);
    int aligned = (stride % sizeof(nk_bf16_t) == 0);
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (!aligned) nk_reduce_moments_strided_bf16_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    else {
        nk_size_t const chunk_limit = (nk_size_t)(NUMKONG_U16_MAX + 1) * 32;
        nk_f32_t sum_low = 0, sum_high = 0, sumsq = 0;
        for (nk_size_t start = 0; start < count; start += chunk_limit) {
            nk_bf16_t const *chunk_ptr = data_ptr + start * stride_elements;
            nk_size_t chunk_count = count - start < chunk_limit ? count - start : chunk_limit;
            nk_f32_t chunk_low, chunk_high, chunk_sumsq;
            if (stride_elements == 1)
                nk_reduce_moments_contiguous_bf16_genoa_(chunk_ptr, chunk_count, &chunk_low, &chunk_high, &chunk_sumsq);
            else
                nk_reduce_moments_split_bf16_serial_(chunk_ptr, chunk_count, stride, &chunk_low, &chunk_high,
                                                     &chunk_sumsq);
            sum_low += chunk_low, sum_high += chunk_high, sumsq += chunk_sumsq;
        }
        *sum_ptr = nk_reduce_moments_join_bf16_serial_(sum_low, sum_high), *sumsq_ptr = sumsq;
    }
}

NUMKONG_INLINE void nk_reduce_moments_contiguous_e4m3_genoa_( //
    nk_e4m3_t const *data_ptr, nk_size_t count,               //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {

    __m512bh ones_bf16x32 = nk_m512bh_from_m512i_(_mm512_set1_epi16(0x3F80)); // bf16(1.0)
    __m512 sum_f32x16 = _mm512_setzero_ps();
    __m512 sumsq_f32x16 = _mm512_setzero_ps();
    nk_size_t idx = 0;

    for (; idx + 32 <= count; idx += 32) {
        __m256i raw_u8x32 = _mm256_loadu_si256((__m256i const *)(data_ptr + idx));
        __m512bh data_bf16x32 = nk_m512bh_from_m512i_(nk_e4m3x32_to_bf16x32_icelake_(raw_u8x32));
        sum_f32x16 = _mm512_dpbf16_ps(sum_f32x16, data_bf16x32, ones_bf16x32);
        sumsq_f32x16 = _mm512_dpbf16_ps(sumsq_f32x16, data_bf16x32, data_bf16x32);
    }

    // Tail: masked load for remaining elements (< 32)
    nk_size_t remaining = count - idx;
    if (remaining > 0) {
        __mmask32 tail_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)remaining);
        __m256i raw_u8x32 = _mm256_maskz_loadu_epi8(tail_m32, data_ptr + idx);
        __m512bh data_bf16x32 = nk_m512bh_from_m512i_(nk_e4m3x32_to_bf16x32_icelake_(raw_u8x32));
        sum_f32x16 = _mm512_dpbf16_ps(sum_f32x16, data_bf16x32, ones_bf16x32);
        sumsq_f32x16 = _mm512_dpbf16_ps(sumsq_f32x16, data_bf16x32, data_bf16x32);
    }

    *sum_ptr = nk_reduce_add_f32x16_skylake_(sum_f32x16);
    *sumsq_ptr = nk_reduce_add_f32x16_skylake_(sumsq_f32x16);
}

NUMKONG_INLINE void nk_reduce_moments_contiguous_e5m2_genoa_( //
    nk_e5m2_t const *data_ptr, nk_size_t count,               //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {

    __m512bh ones_bf16x32 = nk_m512bh_from_m512i_(_mm512_set1_epi16(0x3F80)); // bf16(1.0)
    __m512 sum_f32x16 = _mm512_setzero_ps();
    __m512 sumsq_f32x16 = _mm512_setzero_ps();
    nk_size_t idx = 0;

    for (; idx + 32 <= count; idx += 32) {
        __m256i raw_u8x32 = _mm256_loadu_si256((__m256i const *)(data_ptr + idx));
        __m512bh data_bf16x32 = nk_m512bh_from_m512i_(nk_e5m2x32_to_bf16x32_icelake_(raw_u8x32));
        sum_f32x16 = _mm512_dpbf16_ps(sum_f32x16, data_bf16x32, ones_bf16x32);
        sumsq_f32x16 = _mm512_dpbf16_ps(sumsq_f32x16, data_bf16x32, data_bf16x32);
    }

    // Tail: masked load for remaining elements (< 32)
    nk_size_t remaining = count - idx;
    if (remaining > 0) {
        __mmask32 tail_m32 = (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)remaining);
        __m256i raw_u8x32 = _mm256_maskz_loadu_epi8(tail_m32, data_ptr + idx);
        __m512bh data_bf16x32 = nk_m512bh_from_m512i_(nk_e5m2x32_to_bf16x32_icelake_(raw_u8x32));
        sum_f32x16 = _mm512_dpbf16_ps(sum_f32x16, data_bf16x32, ones_bf16x32);
        sumsq_f32x16 = _mm512_dpbf16_ps(sumsq_f32x16, data_bf16x32, data_bf16x32);
    }

    *sum_ptr = nk_reduce_add_f32x16_skylake_(sum_f32x16);
    *sumsq_ptr = nk_reduce_add_f32x16_skylake_(sumsq_f32x16);
}

#if NUMKONG_TARGET_GENOA
NUMKONG_API nk_status_t nk_reduce_moments_bf16_genoa(             //
    nk_bf16_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_reduce_moments_chunked_bf16_genoa_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

/** Sums and squares @p count E4M3 values @p stride apart, in chunks the accumulators hold. */
NUMKONG_INLINE void nk_reduce_moments_chunked_e4m3_genoa_(        //
    nk_e4m3_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_size_t stride_elements = stride / sizeof(nk_e4m3_t);
    int aligned = (stride % sizeof(nk_e4m3_t) == 0);
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (!aligned) nk_reduce_moments_strided_e4m3_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    else {
        nk_size_t const chunk_limit = (nk_size_t)(NUMKONG_U16_MAX + 1) * 32;
        for (nk_size_t start = 0; start < count; start += chunk_limit) {
            nk_e4m3_t const *chunk_ptr = data_ptr + start * stride_elements;
            nk_size_t chunk_count = count - start < chunk_limit ? count - start : chunk_limit;
            nk_f32_t sum, sumsq;
            if (stride_elements == 1) nk_reduce_moments_contiguous_e4m3_genoa_(chunk_ptr, chunk_count, &sum, &sumsq);
            else nk_reduce_moments_strided_e4m3_serial_(chunk_ptr, chunk_count, stride, &sum, &sumsq);
            if (start == 0) *sum_ptr = sum, *sumsq_ptr = sumsq;
            else *sum_ptr += sum, *sumsq_ptr += sumsq;
        }
    }
}

NUMKONG_API nk_status_t nk_reduce_moments_e4m3_genoa(             //
    nk_e4m3_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_reduce_moments_chunked_e4m3_genoa_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_e5m2_genoa(             //
    nk_e5m2_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t stride_elements = stride / sizeof(nk_e5m2_t);
    int aligned = (stride % sizeof(nk_e5m2_t) == 0);
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (!aligned) nk_reduce_moments_strided_e5m2_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    else {
        nk_size_t const chunk_limit = (nk_size_t)(NUMKONG_U16_MAX + 1) * 32;
        for (nk_size_t start = 0; start < count; start += chunk_limit) {
            nk_e5m2_t const *chunk_ptr = data_ptr + start * stride_elements;
            nk_size_t chunk_count = count - start < chunk_limit ? count - start : chunk_limit;
            nk_f32_t sum, sumsq;
            if (stride_elements == 1) nk_reduce_moments_contiguous_e5m2_genoa_(chunk_ptr, chunk_count, &sum, &sumsq);
            else nk_reduce_moments_strided_e5m2_serial_(chunk_ptr, chunk_count, stride, &sum, &sumsq);
            if (start == 0) *sum_ptr = sum, *sumsq_ptr = sumsq;
            else *sum_ptr += sum, *sumsq_ptr += sumsq;
        }
    }
    return nk_success_k;
}

#endif // NUMKONG_TARGET_GENOA

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_GENOA_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_REDUCE_GENOA_H
