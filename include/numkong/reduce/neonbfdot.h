/**
 *  @file include/numkong/reduce/neonbfdot.h
 *  @author Ash Vardanian
 *  @date February 13, 2026
 *  @brief ARMv8.6-BF16 implementations for the redesigned reduction API.
 *
 *  @sa c/numkong/reduce.h
 */
#ifndef NUMKONG_REDUCE_NEONBFDOT_H
#define NUMKONG_REDUCE_NEONBFDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONBFDOT_

#include "numkong/types.h"         // `nk_bf16_t`
#include "numkong/cast/neon.h"     // `nk_e4m3x8_to_f16x8_neon_`
#include "numkong/cast/serial.h"   // `nk_partial_load_b16x8_serial_`
#include "numkong/reduce/serial.h" // `nk_reduce_moments_strided_bf16_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+bf16")
#endif

/** Adds eight bf16 lanes to the moments, summing lanes of 2^64 and up scaled by 2^-64. */
NUMKONG_INLINE void nk_reduce_moments_bf16x8_neonbfdot_(   //
    uint16x8_t data_u16x8, float32x4_t *sum_low_f32x4_ptr, //
    float32x4_t *sum_high_f32x4_ptr, float32x4_t *sumsq_f32x4_ptr) {
    // The split keeps mixed-sign partial sums within F32; scaling by the multiplier keeps Inf and NaN intact.
    bfloat16x8_t const ones_bf16x8 = vreinterpretq_bf16_u16(nk_splat_u16x8_neon_(0x3F80));
    bfloat16x8_t const high_scale_bf16x8 = vreinterpretq_bf16_u16(nk_splat_u16x8_neon_(0x1F80));
    uint16x8_t const magnitude_u16x8 = vandq_u16(data_u16x8, nk_splat_u16x8_neon_(0x7FFF));
    uint16x8_t const high_u16x8 = vcgeq_u16(magnitude_u16x8, nk_splat_u16x8_neon_(0x5F80));
    bfloat16x8_t const low_bf16x8 = vreinterpretq_bf16_u16(vbicq_u16(data_u16x8, high_u16x8));
    bfloat16x8_t const high_bf16x8 = vreinterpretq_bf16_u16(vandq_u16(data_u16x8, high_u16x8));
    bfloat16x8_t const data_bf16x8 = vreinterpretq_bf16_u16(data_u16x8);
    *sum_low_f32x4_ptr = vbfdotq_f32(*sum_low_f32x4_ptr, low_bf16x8, ones_bf16x8);
    *sum_high_f32x4_ptr = vbfdotq_f32(*sum_high_f32x4_ptr, high_bf16x8, high_scale_bf16x8);
    *sumsq_f32x4_ptr = vbfdotq_f32(*sumsq_f32x4_ptr, data_bf16x8, data_bf16x8);
}

NUMKONG_INLINE void nk_reduce_moments_contiguous_bf16_neonbfdot_( //
    nk_bf16_t const *data_ptr, nk_size_t count,                   //
    nk_f32_t *sum_low_ptr, nk_f32_t *sum_high_ptr, nk_f32_t *sumsq_ptr) {

    float32x4_t sum_low_f32x4 = vdupq_n_f32(0), sum_high_f32x4 = vdupq_n_f32(0), sumsq_f32x4 = vdupq_n_f32(0);
    nk_size_t idx = 0;

    for (; idx + 8 <= count; idx += 8) {
        uint16x8_t data_u16x8 = vld1q_u16((nk_u16_t const *)(data_ptr + idx));
        nk_reduce_moments_bf16x8_neonbfdot_(data_u16x8, &sum_low_f32x4, &sum_high_f32x4, &sumsq_f32x4);
    }

    // Handle tail with type-agnostic partial load
    if (idx < count) {
        nk_b128_vec_t tail_vec;
        nk_partial_load_b16x8_serial_(data_ptr + idx, &tail_vec, count - idx);
        nk_reduce_moments_bf16x8_neonbfdot_(tail_vec.u16x8, &sum_low_f32x4, &sum_high_f32x4, &sumsq_f32x4);
    }

    *sum_low_ptr = vaddvq_f32(sum_low_f32x4), *sum_high_ptr = vaddvq_f32(sum_high_f32x4);
    *sumsq_ptr = vaddvq_f32(sumsq_f32x4);
}

NUMKONG_INLINE void nk_reduce_moments_strided_bf16_neonbfdot_(             //
    nk_bf16_t const *data_ptr, nk_size_t count, nk_size_t stride_elements, //
    nk_f32_t *sum_low_ptr, nk_f32_t *sum_high_ptr, nk_f32_t *sumsq_ptr) {

    float32x4_t sum_low_f32x4 = vdupq_n_f32(0), sum_high_f32x4 = vdupq_n_f32(0), sumsq_f32x4 = vdupq_n_f32(0);
    nk_size_t idx = 0;

    if (stride_elements == 2) {
        for (; idx + 8 < count; idx += 8) {
            uint16x8x2_t loaded_u16x8x2 = vld2q_u16((nk_u16_t const *)(data_ptr + idx * 2));
            nk_reduce_moments_bf16x8_neonbfdot_(loaded_u16x8x2.val[0], &sum_low_f32x4, &sum_high_f32x4, &sumsq_f32x4);
        }
    }
    else if (stride_elements == 3) {
        for (; idx + 8 < count; idx += 8) {
            uint16x8x3_t loaded_u16x8x3 = vld3q_u16((nk_u16_t const *)(data_ptr + idx * 3));
            nk_reduce_moments_bf16x8_neonbfdot_(loaded_u16x8x3.val[0], &sum_low_f32x4, &sum_high_f32x4, &sumsq_f32x4);
        }
    }
    else if (stride_elements == 4) {
        for (; idx + 8 < count; idx += 8) {
            uint16x8x4_t loaded_u16x8x4 = vld4q_u16((nk_u16_t const *)(data_ptr + idx * 4));
            nk_reduce_moments_bf16x8_neonbfdot_(loaded_u16x8x4.val[0], &sum_low_f32x4, &sum_high_f32x4, &sumsq_f32x4);
        }
    }

    // Gather tail into contiguous buffer, then dot with ones
    if (idx < count) {
        nk_b128_vec_t tail_vec = {0};
        nk_size_t remaining = count - idx;
        for (nk_size_t k = 0; k < remaining; ++k)
            tail_vec.u16s[k] = *(nk_u16_t const *)(data_ptr + (idx + k) * stride_elements);
        nk_reduce_moments_bf16x8_neonbfdot_(tail_vec.u16x8, &sum_low_f32x4, &sum_high_f32x4, &sumsq_f32x4);
    }

    *sum_low_ptr = vaddvq_f32(sum_low_f32x4), *sum_high_ptr = vaddvq_f32(sum_high_f32x4);
    *sumsq_ptr = vaddvq_f32(sumsq_f32x4);
}

NUMKONG_INLINE void nk_reduce_moments_chunked_bf16_neonbfdot_(    //
    nk_bf16_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_size_t stride_elements = stride / sizeof(nk_bf16_t);
    int aligned = (stride % sizeof(nk_bf16_t) == 0);
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (!aligned || stride_elements == 0)
        nk_reduce_moments_strided_bf16_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    else {
        nk_size_t const chunk_limit = (nk_size_t)(NUMKONG_U16_MAX + 1) * 8;
        nk_f32_t sum_low = 0, sum_high = 0, sumsq = 0;
        for (nk_size_t start = 0; start < count; start += chunk_limit) {
            nk_bf16_t const *chunk_ptr = data_ptr + start * stride_elements;
            nk_size_t chunk_count = count - start < chunk_limit ? count - start : chunk_limit;
            nk_f32_t chunk_low, chunk_high, chunk_sumsq;
            if (stride_elements == 1)
                nk_reduce_moments_contiguous_bf16_neonbfdot_(chunk_ptr, chunk_count, &chunk_low, &chunk_high,
                                                             &chunk_sumsq);
            else if (stride_elements <= 4)
                nk_reduce_moments_strided_bf16_neonbfdot_(chunk_ptr, chunk_count, stride_elements, &chunk_low,
                                                          &chunk_high, &chunk_sumsq);
            else
                nk_reduce_moments_split_bf16_serial_(chunk_ptr, chunk_count, stride, &chunk_low, &chunk_high,
                                                     &chunk_sumsq);
            sum_low += chunk_low, sum_high += chunk_high, sumsq += chunk_sumsq;
        }
        *sum_ptr = nk_reduce_moments_join_bf16_serial_(sum_low, sum_high), *sumsq_ptr = sumsq;
    }
}

#if NUMKONG_TARGET_NEONBFDOT
NUMKONG_API nk_status_t nk_reduce_moments_bf16_neonbfdot(         //
    nk_bf16_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    nk_assert_(stream == NUMKONG_NULL);
    nk_reduce_moments_chunked_bf16_neonbfdot_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

#endif // NUMKONG_TARGET_NEONBFDOT

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONBFDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_REDUCE_NEONBFDOT_H
