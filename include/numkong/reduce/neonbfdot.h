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

/** Adds eight bf16 lanes to the sum and the sum of squares. */
NUMKONG_INLINE void nk_reduce_moments_bf16x8_neonbfdot_( //
    uint16x8_t data_u16x8, float32x4_t *sum_f32x4, float32x4_t *sumsq_f32x4) {
    bfloat16x8_t const ones_bf16x8 = vreinterpretq_bf16_u16(nk_splat_u16x8_neon_(0x3F80));
    bfloat16x8_t const data_bf16x8 = vreinterpretq_bf16_u16(data_u16x8);
    *sum_f32x4 = vbfdotq_f32(*sum_f32x4, data_bf16x8, ones_bf16x8);
    *sumsq_f32x4 = vbfdotq_f32(*sumsq_f32x4, data_bf16x8, data_bf16x8);
}

NUMKONG_INLINE void nk_reduce_moments_contiguous_bf16_neonbfdot_( //
    nk_bf16_t const *data_ptr, nk_size_t count,                   //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {

    float32x4_t sum_f32x4 = vdupq_n_f32(0), sumsq_f32x4 = vdupq_n_f32(0);
    nk_size_t idx = 0;

    for (; idx + 8 <= count; idx += 8) {
        uint16x8_t data_u16x8 = vld1q_u16((nk_u16_t const *)(data_ptr + idx));
        nk_reduce_moments_bf16x8_neonbfdot_(data_u16x8, &sum_f32x4, &sumsq_f32x4);
    }

    // Handle tail with type-agnostic partial load
    if (idx < count) {
        nk_b128_vec_t tail_vec;
        nk_partial_load_b16x8_serial_(data_ptr + idx, &tail_vec, count - idx);
        nk_reduce_moments_bf16x8_neonbfdot_(tail_vec.u16x8, &sum_f32x4, &sumsq_f32x4);
    }

    *sum_ptr = vaddvq_f32(sum_f32x4), *sumsq_ptr = vaddvq_f32(sumsq_f32x4);
}

NUMKONG_INLINE void nk_reduce_moments_strided_bf16_neonbfdot_(             //
    nk_bf16_t const *data_ptr, nk_size_t count, nk_size_t stride_elements, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {

    float32x4_t sum_f32x4 = vdupq_n_f32(0), sumsq_f32x4 = vdupq_n_f32(0);
    nk_size_t idx = 0;

    if (stride_elements == 2) {
        for (; idx + 8 < count; idx += 8) {
            uint16x8x2_t loaded_u16x8x2 = vld2q_u16((nk_u16_t const *)(data_ptr + idx * 2));
            nk_reduce_moments_bf16x8_neonbfdot_(loaded_u16x8x2.val[0], &sum_f32x4, &sumsq_f32x4);
        }
    }
    else if (stride_elements == 3) {
        for (; idx + 8 < count; idx += 8) {
            uint16x8x3_t loaded_u16x8x3 = vld3q_u16((nk_u16_t const *)(data_ptr + idx * 3));
            nk_reduce_moments_bf16x8_neonbfdot_(loaded_u16x8x3.val[0], &sum_f32x4, &sumsq_f32x4);
        }
    }
    else if (stride_elements == 4) {
        for (; idx + 8 < count; idx += 8) {
            uint16x8x4_t loaded_u16x8x4 = vld4q_u16((nk_u16_t const *)(data_ptr + idx * 4));
            nk_reduce_moments_bf16x8_neonbfdot_(loaded_u16x8x4.val[0], &sum_f32x4, &sumsq_f32x4);
        }
    }

    // Gather tail into contiguous buffer, then dot with ones
    if (idx < count) {
        nk_b128_vec_t tail_vec = {0};
        nk_size_t remaining = count - idx;
        for (nk_size_t k = 0; k < remaining; ++k)
            tail_vec.u16s[k] = *(nk_u16_t const *)(data_ptr + (idx + k) * stride_elements);
        nk_reduce_moments_bf16x8_neonbfdot_(tail_vec.u16x8, &sum_f32x4, &sumsq_f32x4);
    }

    *sum_ptr = vaddvq_f32(sum_f32x4), *sumsq_ptr = vaddvq_f32(sumsq_f32x4);
}

NUMKONG_INLINE void nk_reduce_moments_chunked_bf16_neonbfdot_(    //
    nk_bf16_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_size_t stride_elements = stride / sizeof(nk_bf16_t);
    int aligned = (stride % sizeof(nk_bf16_t) == 0);
    nk_size_t const chunk_limit = (nk_size_t)(NUMKONG_U16_MAX + 1) * 8;
    nk_reduce_bf16_fixed_moments_t moments = {{0}, {0}, 0, 0, 0};
    for (nk_size_t start = 0; start < count; start += chunk_limit) {
        nk_bf16_t const *chunk_ptr = (nk_bf16_t const *)((nk_byte_t const *)data_ptr + start * stride);
        nk_size_t chunk_count = count - start < chunk_limit ? count - start : chunk_limit;
        nk_f32_t sum, sumsq;
        if (stride == sizeof(nk_bf16_t))
            nk_reduce_moments_contiguous_bf16_neonbfdot_(chunk_ptr, chunk_count, &sum, &sumsq);
        else if (aligned && stride_elements >= 2 && stride_elements <= 4)
            nk_reduce_moments_strided_bf16_neonbfdot_(chunk_ptr, chunk_count, stride_elements, &sum, &sumsq);
        else nk_reduce_moments_strided_bf16_serial_(chunk_ptr, chunk_count, stride, &sum, &sumsq);
        if (chunk_count == count && nk_reduce_moments_in_range_bf16_serial_(sumsq, count)) {
            *sum_ptr = sum, *sumsq_ptr = sumsq;
            return;
        }
        nk_reduce_fixed_moments_add_chunk_bf16_serial_(&moments, chunk_ptr, chunk_count, stride, sum, sumsq);
    }
    nk_reduce_moments_finish_bf16_serial_(&moments, data_ptr, count, stride, sum_ptr, sumsq_ptr);
}

#if NUMKONG_TARGET_NEONBFDOT
#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_bf16_neonbfdot(         //
    nk_bf16_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_reduce_moments_chunked_bf16_neonbfdot_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE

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
