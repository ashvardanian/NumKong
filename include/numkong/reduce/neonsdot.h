/**
 *  @file include/numkong/reduce/neonsdot.h
 *  @author Ash Vardanian
 *  @date February 13, 2026
 *  @brief ARMv8.4-DotProd implementations for the redesigned reduction API, moments.
 *
 *  @sa c/numkong/reduce.h
 */
#ifndef NUMKONG_REDUCE_NEONSDOT_H
#define NUMKONG_REDUCE_NEONSDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONSDOT_

#include "numkong/types.h"         // `nk_u64_t`
#include "numkong/cast/neon.h"     // `nk_partial_load_b8x16_neon_`
#include "numkong/reduce/serial.h" // `nk_reduce_moments_strided_i8_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+dotprod"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")
#endif

NUMKONG_INLINE void nk_reduce_moments_contiguous_i8_neonsdot_( //
    nk_i8_t const *data_ptr, nk_size_t count,                  //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    int8x16_t ones_i8x16 = vdupq_n_s8(1);
    int32x4_t sum_i32x4 = vdupq_n_s32(0);
    int32x4_t sumsq_i32x4 = vdupq_n_s32(0);
    nk_size_t idx = 0;
    for (; idx + 16 <= count; idx += 16) {
        int8x16_t data_i8x16 = vld1q_s8(data_ptr + idx);
        sum_i32x4 = vdotq_s32(sum_i32x4, data_i8x16, ones_i8x16);
        sumsq_i32x4 = vdotq_s32(sumsq_i32x4, data_i8x16, data_i8x16);
    }
    // Widen i32 → i64 and horizontal reduce
    int64x2_t sum_i64x2 = vpaddlq_s32(sum_i32x4);
    nk_i64_t sum = vgetq_lane_s64(sum_i64x2, 0) + vgetq_lane_s64(sum_i64x2, 1);
    uint64x2_t sumsq_u64x2 = vpaddlq_u32(vreinterpretq_u32_s32(sumsq_i32x4));
    nk_u64_t sumsq = vgetq_lane_u64(sumsq_u64x2, 0) + vgetq_lane_u64(sumsq_u64x2, 1);
    for (; idx < count; ++idx) {
        nk_i64_t value = (nk_i64_t)data_ptr[idx];
        sum += value, sumsq += (nk_u64_t)(value * value);
    }
    *sum_ptr = sum;
    *sumsq_ptr = sumsq;
}

NUMKONG_INLINE void nk_reduce_moments_strided_i8_neonsdot_(              //
    nk_i8_t const *data_ptr, nk_size_t count, nk_size_t stride_elements, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    int8x16_t ones_i8x16 = vdupq_n_s8(1);
    int32x4_t sum_i32x4 = vdupq_n_s32(0);
    int32x4_t sumsq_i32x4 = vdupq_n_s32(0);
    nk_size_t idx = 0;
    if (stride_elements == 2) {
        for (; idx + 16 < count; idx += 16) {
            int8x16x2_t loaded_i8x16x2 = vld2q_s8(data_ptr + idx * 2);
            int8x16_t data_i8x16 = loaded_i8x16x2.val[0];
            sum_i32x4 = vdotq_s32(sum_i32x4, data_i8x16, ones_i8x16);
            sumsq_i32x4 = vdotq_s32(sumsq_i32x4, data_i8x16, data_i8x16);
        }
    }
    else if (stride_elements == 3) {
        for (; idx + 16 < count; idx += 16) {
            int8x16x3_t loaded_i8x16x3 = vld3q_s8(data_ptr + idx * 3);
            int8x16_t data_i8x16 = loaded_i8x16x3.val[0];
            sum_i32x4 = vdotq_s32(sum_i32x4, data_i8x16, ones_i8x16);
            sumsq_i32x4 = vdotq_s32(sumsq_i32x4, data_i8x16, data_i8x16);
        }
    }
    else if (stride_elements == 4) {
        for (; idx + 16 < count; idx += 16) {
            int8x16x4_t loaded_i8x16x4 = vld4q_s8(data_ptr + idx * 4);
            int8x16_t data_i8x16 = loaded_i8x16x4.val[0];
            sum_i32x4 = vdotq_s32(sum_i32x4, data_i8x16, ones_i8x16);
            sumsq_i32x4 = vdotq_s32(sumsq_i32x4, data_i8x16, data_i8x16);
        }
    }
    // Widen i32 → i64 and horizontal reduce
    int64x2_t sum_i64x2 = vpaddlq_s32(sum_i32x4);
    nk_i64_t sum = vgetq_lane_s64(sum_i64x2, 0) + vgetq_lane_s64(sum_i64x2, 1);
    uint64x2_t sumsq_u64x2 = vpaddlq_u32(vreinterpretq_u32_s32(sumsq_i32x4));
    nk_u64_t sumsq = vgetq_lane_u64(sumsq_u64x2, 0) + vgetq_lane_u64(sumsq_u64x2, 1);
    for (; idx < count; ++idx) {
        nk_i64_t value = (nk_i64_t)data_ptr[idx * stride_elements];
        sum += value, sumsq += (nk_u64_t)(value * value);
    }
    *sum_ptr = sum;
    *sumsq_ptr = sumsq;
}

NUMKONG_INLINE void nk_reduce_moments_chunked_i8_neonsdot_(     //
    nk_i8_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_size_t stride_elements = stride / sizeof(nk_i8_t);
    int aligned = (stride % sizeof(nk_i8_t) == 0);
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (!aligned) nk_reduce_moments_strided_i8_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    else {
        nk_size_t const chunk_limit = (nk_size_t)32768 * 16;
        for (nk_size_t start = 0; start < count; start += chunk_limit) {
            nk_i8_t const *chunk_ptr = data_ptr + start * stride_elements;
            nk_size_t chunk_count = count - start < chunk_limit ? count - start : chunk_limit;
            nk_i64_t sum;
            nk_u64_t sumsq;
            if (stride_elements == 1) nk_reduce_moments_contiguous_i8_neonsdot_(chunk_ptr, chunk_count, &sum, &sumsq);
            else if (stride_elements <= 4)
                nk_reduce_moments_strided_i8_neonsdot_(chunk_ptr, chunk_count, stride_elements, &sum, &sumsq);
            else nk_reduce_moments_strided_i8_serial_(chunk_ptr, chunk_count, stride, &sum, &sumsq);
            if (start == 0) *sum_ptr = sum, *sumsq_ptr = sumsq;
            else
                *sum_ptr = nk_saturating_add_i64_serial_(*sum_ptr, sum),
                *sumsq_ptr = nk_saturating_add_u64_serial_(*sumsq_ptr, sumsq);
        }
    }
}

NUMKONG_INLINE void nk_reduce_moments_contiguous_u8_neonsdot_( //
    nk_u8_t const *data_ptr, nk_size_t count,                  //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    uint8x16_t ones_u8x16 = vdupq_n_u8(1);
    uint32x4_t sum_u32x4 = vdupq_n_u32(0);
    uint32x4_t sumsq_u32x4 = vdupq_n_u32(0);
    nk_size_t idx = 0;
    for (; idx + 16 <= count; idx += 16) {
        uint8x16_t data_u8x16 = vld1q_u8(data_ptr + idx);
        sum_u32x4 = vdotq_u32(sum_u32x4, data_u8x16, ones_u8x16);
        sumsq_u32x4 = vdotq_u32(sumsq_u32x4, data_u8x16, data_u8x16);
    }
    uint64x2_t sum_u64x2 = vpaddlq_u32(sum_u32x4);
    nk_u64_t sum = vgetq_lane_u64(sum_u64x2, 0) + vgetq_lane_u64(sum_u64x2, 1);
    uint64x2_t sumsq_u64x2 = vpaddlq_u32(sumsq_u32x4);
    nk_u64_t sumsq = vgetq_lane_u64(sumsq_u64x2, 0) + vgetq_lane_u64(sumsq_u64x2, 1);
    for (; idx < count; ++idx) {
        nk_u64_t value = (nk_u64_t)data_ptr[idx];
        sum += value, sumsq += value * value;
    }
    *sum_ptr = sum;
    *sumsq_ptr = sumsq;
}

NUMKONG_INLINE void nk_reduce_moments_strided_u8_neonsdot_(              //
    nk_u8_t const *data_ptr, nk_size_t count, nk_size_t stride_elements, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    uint8x16_t ones_u8x16 = vdupq_n_u8(1);
    uint32x4_t sum_u32x4 = vdupq_n_u32(0);
    uint32x4_t sumsq_u32x4 = vdupq_n_u32(0);
    nk_size_t idx = 0;
    if (stride_elements == 2) {
        for (; idx + 16 < count; idx += 16) {
            uint8x16x2_t loaded_u8x16x2 = vld2q_u8(data_ptr + idx * 2);
            uint8x16_t data_u8x16 = loaded_u8x16x2.val[0];
            sum_u32x4 = vdotq_u32(sum_u32x4, data_u8x16, ones_u8x16);
            sumsq_u32x4 = vdotq_u32(sumsq_u32x4, data_u8x16, data_u8x16);
        }
    }
    else if (stride_elements == 3) {
        for (; idx + 16 < count; idx += 16) {
            uint8x16x3_t loaded_u8x16x3 = vld3q_u8(data_ptr + idx * 3);
            uint8x16_t data_u8x16 = loaded_u8x16x3.val[0];
            sum_u32x4 = vdotq_u32(sum_u32x4, data_u8x16, ones_u8x16);
            sumsq_u32x4 = vdotq_u32(sumsq_u32x4, data_u8x16, data_u8x16);
        }
    }
    else if (stride_elements == 4) {
        for (; idx + 16 < count; idx += 16) {
            uint8x16x4_t loaded_u8x16x4 = vld4q_u8(data_ptr + idx * 4);
            uint8x16_t data_u8x16 = loaded_u8x16x4.val[0];
            sum_u32x4 = vdotq_u32(sum_u32x4, data_u8x16, ones_u8x16);
            sumsq_u32x4 = vdotq_u32(sumsq_u32x4, data_u8x16, data_u8x16);
        }
    }
    uint64x2_t sum_u64x2 = vpaddlq_u32(sum_u32x4);
    nk_u64_t sum = vgetq_lane_u64(sum_u64x2, 0) + vgetq_lane_u64(sum_u64x2, 1);
    uint64x2_t sumsq_u64x2 = vpaddlq_u32(sumsq_u32x4);
    nk_u64_t sumsq = vgetq_lane_u64(sumsq_u64x2, 0) + vgetq_lane_u64(sumsq_u64x2, 1);
    for (; idx < count; ++idx) {
        nk_u64_t value = (nk_u64_t)data_ptr[idx * stride_elements];
        sum += value, sumsq += value * value;
    }
    *sum_ptr = sum;
    *sumsq_ptr = sumsq;
}

NUMKONG_INLINE void nk_reduce_moments_chunked_u8_neonsdot_(     //
    nk_u8_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    nk_size_t stride_elements = stride / sizeof(nk_u8_t);
    int aligned = (stride % sizeof(nk_u8_t) == 0);
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (!aligned) nk_reduce_moments_strided_u8_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    else {
        nk_size_t const chunk_limit = (nk_size_t)16384 * 16;
        for (nk_size_t start = 0; start < count; start += chunk_limit) {
            nk_u8_t const *chunk_ptr = data_ptr + start * stride_elements;
            nk_size_t chunk_count = count - start < chunk_limit ? count - start : chunk_limit;
            nk_u64_t sum, sumsq;
            if (stride_elements == 1) nk_reduce_moments_contiguous_u8_neonsdot_(chunk_ptr, chunk_count, &sum, &sumsq);
            else if (stride_elements <= 4)
                nk_reduce_moments_strided_u8_neonsdot_(chunk_ptr, chunk_count, stride_elements, &sum, &sumsq);
            else nk_reduce_moments_strided_u8_serial_(chunk_ptr, chunk_count, stride, &sum, &sumsq);
            if (start == 0) *sum_ptr = sum, *sumsq_ptr = sumsq;
            else
                *sum_ptr = nk_saturating_add_u64_serial_(*sum_ptr, sum),
                *sumsq_ptr = nk_saturating_add_u64_serial_(*sumsq_ptr, sumsq);
        }
    }
}

/** Adds 16 E2M3 values times eight and their squares to I64 totals, each SDOT step widened once. */
NUMKONG_INLINE void nk_reduce_moments_e2m3x16_update_neonsdot_(uint8x16_t codes_u8x16, int64x2_t *sum_i64x2,
                                                               int64x2_t *sumsq_i64x2) {
    int8x16_t const values_i8x16 = nk_e2m3x16_to_i8x16_neon_(codes_u8x16);
    int32x4_t const zeros_i32x4 = vdupq_n_s32(0);
    *sum_i64x2 = vpadalq_s32(*sum_i64x2, vdotq_s32(zeros_i32x4, values_i8x16, vdupq_n_s8(1)));
    *sumsq_i64x2 = vpadalq_s32(*sumsq_i64x2, vdotq_s32(zeros_i32x4, values_i8x16, values_i8x16));
}

/** Sums E2M3 values one to four bytes apart, and their squares, from one decode at eight times
 *  their values: integer totals, converted to F32 once. */
NUMKONG_INLINE void nk_reduce_moments_strided_e2m3_neonsdot_(              //
    nk_e2m3_t const *data_ptr, nk_size_t count, nk_size_t stride_elements, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_u8_t const *bytes = (nk_u8_t const *)data_ptr;
    int64x2_t sum_i64x2 = vdupq_n_s64(0), sumsq_i64x2 = vdupq_n_s64(0);
    nk_size_t index = 0;
    // Interleaved loads read past a step's last code, so strided steps stop one code early
    nk_size_t const full_steps_end = stride_elements == 1 ? count : count - 1;
    for (; index + 16 <= full_steps_end; index += 16) {
        nk_u8_t const *step = bytes + index * stride_elements;
        uint8x16_t codes_u8x16;
        if (stride_elements == 1) codes_u8x16 = vld1q_u8(step);
        else if (stride_elements == 2) codes_u8x16 = vld2q_u8(step).val[0];
        else if (stride_elements == 3) codes_u8x16 = vld3q_u8(step).val[0];
        else codes_u8x16 = vld4q_u8(step).val[0];
        nk_reduce_moments_e2m3x16_update_neonsdot_(codes_u8x16, &sum_i64x2, &sumsq_i64x2);
    }
    if (index < count) {
        // Missing codes read as zeros, which add nothing
        nk_b128_vec_t parts_vec[4];
        nk_size_t const tail_bytes = (count - index - 1) * stride_elements + 1;
        nk_u8_t const *step = bytes + index * stride_elements;
        nk_partial_load_b8x16_neon_(step, &parts_vec[0], tail_bytes < 16 ? tail_bytes : 16);
        nk_partial_load_b8x16_neon_(step + 16, &parts_vec[1],
                                    tail_bytes > 32   ? 16
                                    : tail_bytes > 16 ? tail_bytes - 16
                                                      : 0);
        nk_partial_load_b8x16_neon_(step + 32, &parts_vec[2],
                                    tail_bytes > 48   ? 16
                                    : tail_bytes > 32 ? tail_bytes - 32
                                                      : 0);
        nk_partial_load_b8x16_neon_(step + 48, &parts_vec[3], tail_bytes > 48 ? tail_bytes - 48 : 0);
        nk_byte_t const *tail = (nk_byte_t const *)parts_vec;
        uint8x16_t codes_u8x16;
        if (stride_elements == 1) codes_u8x16 = parts_vec[0].u8x16;
        else if (stride_elements == 2) codes_u8x16 = vld2q_u8(tail).val[0];
        else if (stride_elements == 3) codes_u8x16 = vld3q_u8(tail).val[0];
        else codes_u8x16 = vld4q_u8(tail).val[0];
        nk_reduce_moments_e2m3x16_update_neonsdot_(codes_u8x16, &sum_i64x2, &sumsq_i64x2);
    }
    *sum_ptr = (nk_f32_t)vaddvq_s64(sum_i64x2) * 0.125f;
    *sumsq_ptr = (nk_f32_t)vaddvq_s64(sumsq_i64x2) * 0.015625f;
}

NUMKONG_INLINE void nk_reduce_moments_chunked_e2m3_neonsdot_(     //
    nk_e2m3_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr) {
    nk_size_t stride_elements = stride / sizeof(nk_e2m3_t);
    int aligned = (stride % sizeof(nk_e2m3_t) == 0);
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (!aligned || stride_elements == 0 || stride_elements > 4)
        nk_reduce_moments_strided_e2m3_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    else nk_reduce_moments_strided_e2m3_neonsdot_(data_ptr, count, stride_elements, sum_ptr, sumsq_ptr);
}

/** Sums U4 nibbles and their squares through UDOT, widening each step's lanes, sixteen bytes at a
 *  time. */
NUMKONG_INLINE void nk_reduce_moments_contiguous_u4_neonsdot_( //
    nk_u4x2_t const *data_ptr, nk_size_t count,                //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    uint8x16_t const mask_u8x16 = vdupq_n_u8(0x0F), ones_u8x16 = vdupq_n_u8(1);
    uint32x4_t const zeros_u32x4 = vdupq_n_u32(0);
    uint64x2_t sum_u64x2 = vdupq_n_u64(0), sumsq_u64x2 = vdupq_n_u64(0);
    unsigned char const *bytes = (unsigned char const *)data_ptr;
    nk_size_t const bytes_count = count / NUMKONG_NIBBLES_PER_BYTE;
    for (nk_size_t index = 0; index < bytes_count; index += 16) {
        nk_b128_vec_t bytes_vec;
        if (index + 16 <= bytes_count) bytes_vec.u8x16 = vld1q_u8(bytes + index);
        else nk_partial_load_b8x16_neon_(bytes + index, &bytes_vec, bytes_count - index);
        uint8x16_t const low_u8x16 = vandq_u8(bytes_vec.u8x16, mask_u8x16);
        uint8x16_t const high_u8x16 = vshrq_n_u8(bytes_vec.u8x16, 4);
        sum_u64x2 = vpadalq_u32(sum_u64x2,
                                vdotq_u32(vdotq_u32(zeros_u32x4, low_u8x16, ones_u8x16), high_u8x16, ones_u8x16));
        sumsq_u64x2 = vpadalq_u32(sumsq_u64x2,
                                  vdotq_u32(vdotq_u32(zeros_u32x4, low_u8x16, low_u8x16), high_u8x16, high_u8x16));
    }
    *sum_ptr = vaddvq_u64(sum_u64x2), *sumsq_ptr = vaddvq_u64(sumsq_u64x2);
}

/** Sums I4 nibbles and their squares through SDOT, each nibble sign-extended into its byte. */
NUMKONG_INLINE void nk_reduce_moments_contiguous_i4_neonsdot_( //
    nk_i4x2_t const *data_ptr, nk_size_t count,                //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr) {
    int8x16_t const ones_i8x16 = vdupq_n_s8(1);
    int32x4_t const zeros_i32x4 = vdupq_n_s32(0);
    int64x2_t sum_i64x2 = vdupq_n_s64(0), sumsq_i64x2 = vdupq_n_s64(0);
    unsigned char const *bytes = (unsigned char const *)data_ptr;
    nk_size_t const bytes_count = count / NUMKONG_NIBBLES_PER_BYTE;
    for (nk_size_t index = 0; index < bytes_count; index += 16) {
        nk_b128_vec_t bytes_vec;
        if (index + 16 <= bytes_count) bytes_vec.u8x16 = vld1q_u8(bytes + index);
        else nk_partial_load_b8x16_neon_(bytes + index, &bytes_vec, bytes_count - index);
        int8x16_t const packed_i8x16 = vreinterpretq_s8_u8(bytes_vec.u8x16);
        int8x16_t const low_i8x16 = vshrq_n_s8(vshlq_n_s8(packed_i8x16, 4), 4);
        int8x16_t const high_i8x16 = vshrq_n_s8(packed_i8x16, 4);
        sum_i64x2 = vpadalq_s32(sum_i64x2,
                                vdotq_s32(vdotq_s32(zeros_i32x4, low_i8x16, ones_i8x16), high_i8x16, ones_i8x16));
        sumsq_i64x2 = vpadalq_s32(sumsq_i64x2,
                                  vdotq_s32(vdotq_s32(zeros_i32x4, low_i8x16, low_i8x16), high_i8x16, high_i8x16));
    }
    *sum_ptr = vaddvq_s64(sum_i64x2), *sumsq_ptr = (nk_u64_t)vaddvq_s64(sumsq_i64x2);
}

#if NUMKONG_TARGET_NEONSDOT
#if NUMKONG_FAMILY_REDUCE
NUMKONG_API nk_status_t nk_reduce_moments_i8_neonsdot(          //
    nk_i8_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_chunked_i8_neonsdot_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_u8_neonsdot(          //
    nk_u8_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_chunked_u8_neonsdot_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_e2m3_neonsdot(          //
    nk_e2m3_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_f32_t *sum_ptr, nk_f32_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_reduce_moments_chunked_e2m3_neonsdot_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_u4_neonsdot(            //
    nk_u4x2_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_u64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (stride == 1) nk_reduce_moments_contiguous_u4_neonsdot_(data_ptr, count, sum_ptr, sumsq_ptr);
    else nk_reduce_moments_strided_u4_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_reduce_moments_i4_neonsdot(            //
    nk_i4x2_t const *data_ptr, nk_size_t count, nk_size_t stride, //
    nk_i64_t *sum_ptr, nk_u64_t *sumsq_ptr, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (count == 0) *sum_ptr = 0, *sumsq_ptr = 0;
    else if (stride == 1) nk_reduce_moments_contiguous_i4_neonsdot_(data_ptr, count, sum_ptr, sumsq_ptr);
    else nk_reduce_moments_strided_i4_serial_(data_ptr, count, stride, sum_ptr, sumsq_ptr);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_REDUCE

#endif // NUMKONG_TARGET_NEONSDOT

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONSDOT_
#endif // NUMKONG_ARCH_ARM64_
#endif // NUMKONG_REDUCE_NEONSDOT_H
