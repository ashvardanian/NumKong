/**
 *  @file include/numkong/attention/neon.h
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief Arm NEON ragged attention backend and rotary position embeddings.
 *
 *  @sa c/numkong/attention.h
 *
 *  Baseline backend for Armv8 cores without the dot-product extensions, in the @c haswell shape:
 *  BF16 and F16 planes keep their source encoding, E4M3 widens exactly to F16 at pack, and every
 *  value widens to F32 inside the hot loops, four lanes per FMA. Scores keep four KV rows in flight
 *  over panels of 512 keys under the family's base-2 streaming softmax. I8 scores stay exact in I32
 *  through widening multiplies, and the family's U8 weights times I8 values add exactly in I32
 *  before one F32 conversion per panel. Channels pad to 8 for floats and 16 for I8, and heads
 *  deeper than 256 route to the serial kernels under this capability.
 */
#ifndef NUMKONG_ATTENTION_NEON_H
#define NUMKONG_ATTENTION_NEON_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEON_

#include <arm_neon.h>

#include "numkong/types.h"
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`, `nk_attention_pack_directory_serial_`
#include "numkong/cast/neon.h"        // `nk_bf16x4_to_f32x4_neon_`, `nk_e4m3x8_to_f16x8_neon_`
#include "numkong/each/neon.h"        // `nk_exp2_f32x4_neon_`, `nk_exp2_u8_i32x4_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8-a+simd"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8-a+simd")
#endif

enum {

    /** KV panel width in positions; the F32 score row (2 KB) stays L1-resident. */
    nk_attention_panel_neon_k = 512,

    /** Deepest head this backend handles in scratch; deeper heads route to the serial kernel. */
    nk_attention_max_depth_neon_k = 256,
};

/** Widens @p count BF16 query elements to F32 into @p destination, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_widen_bf16_neon_(void const *source, nk_f32_t *destination, nk_size_t count,
                                                  nk_size_t padded) {
    nk_bf16_t const *elements = (nk_bf16_t const *)source;
    nk_size_t channel_idx = 0;
    for (; channel_idx + 4 <= count; channel_idx += 4)
        vst1q_f32(destination + channel_idx, nk_load_bf16x4_as_f32_neon_(elements + channel_idx));
    if (channel_idx < count) {
        nk_b64_vec_t elements_vec;
        nk_partial_load_b16x4_neon_(elements + channel_idx, &elements_vec, count - channel_idx);
        vst1q_f32(destination + channel_idx, nk_bf16x4_to_f32x4_neon_(elements_vec.u16x4));
        channel_idx += 4;
    }
    for (; channel_idx < padded; channel_idx += 4) vst1q_f32(destination + channel_idx, vdupq_n_f32(0));
}

/** Widens @p count F16 query elements to F32 into @p destination, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_widen_f16_neon_(void const *source, nk_f32_t *destination, nk_size_t count,
                                                 nk_size_t padded) {
    nk_f16_t const *elements = (nk_f16_t const *)source;
    nk_size_t channel_idx = 0;
    for (; channel_idx + 4 <= count; channel_idx += 4)
        vst1q_f32(destination + channel_idx, nk_load_f16x4_as_f32_neon_(elements + channel_idx));
    if (channel_idx < count) {
        nk_b64_vec_t elements_vec;
        nk_partial_load_b16x4_neon_(elements + channel_idx, &elements_vec, count - channel_idx);
        vst1q_f32(destination + channel_idx, vcvt_f32_f16(vreinterpret_f16_u16(elements_vec.u16x4)));
        channel_idx += 4;
    }
    for (; channel_idx < padded; channel_idx += 4) vst1q_f32(destination + channel_idx, vdupq_n_f32(0));
}

/** Widens @p count E4M3 query elements to F32 into @p destination, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_widen_e4m3_neon_(void const *source, nk_f32_t *destination, nk_size_t count,
                                                  nk_size_t padded) {
    nk_e4m3_t const *elements = (nk_e4m3_t const *)source;
    nk_size_t channel_idx = 0;
    for (; channel_idx + 4 <= count; channel_idx += 4)
        vst1q_f32(destination + channel_idx, nk_load_e4m3x4_as_f32_neon_(elements + channel_idx));
    if (channel_idx < count) {
        nk_b32_vec_t tail_vec;
        nk_partial_load_b8x4_neon_(elements + channel_idx, &tail_vec, count - channel_idx);
        vst1q_f32(destination + channel_idx, nk_e4m3x4_to_f32x4_neon_(tail_vec));
        channel_idx += 4;
    }
    for (; channel_idx < padded; channel_idx += 4) vst1q_f32(destination + channel_idx, vdupq_n_f32(0));
}

/** Copies @p count 16-bit values into @p destination, zeroed up to @p padded, a multiple of 8. */
NUMKONG_INLINE void nk_attention_copy_row_b16_neon_(void const *source, nk_u16_t *destination, nk_size_t count,
                                                    nk_size_t padded) {
    nk_u16_t const *elements = (nk_u16_t const *)source;
    for (nk_size_t channel_idx = 0; channel_idx < padded; channel_idx += 8) {
        nk_b128_vec_t elements_vec;
        if (channel_idx + 8 <= count) elements_vec.u16x8 = vld1q_u16(elements + channel_idx);
        else
            nk_partial_load_b16x8_neon_(elements + channel_idx, &elements_vec,
                                        channel_idx < count ? count - channel_idx : 0);
        vst1q_u16(destination + channel_idx, elements_vec.u16x8);
    }
}

/** Copies @p count bytes into @p destination, zeroing it up to @p padded, a multiple of 16. */
NUMKONG_INLINE void nk_attention_copy_row_b8_neon_(void const *source, nk_u8_t *destination, nk_size_t count,
                                                   nk_size_t padded) {
    nk_u8_t const *bytes = (nk_u8_t const *)source;
    for (nk_size_t byte_idx = 0; byte_idx < padded; byte_idx += 16) {
        nk_b128_vec_t bytes_vec;
        if (byte_idx + 16 <= count) bytes_vec.u8x16 = vld1q_u8(bytes + byte_idx);
        else nk_partial_load_b8x16_neon_(bytes + byte_idx, &bytes_vec, byte_idx < count ? count - byte_idx : 0);
        vst1q_u8(destination + byte_idx, bytes_vec.u8x16);
    }
}

/** Widens @p count E4M3 values exactly to F16 into @p destination, zeroing it up to @p padded, a
 *  multiple of 8. */
NUMKONG_INLINE void nk_attention_e4m3_row_to_f16_neon_(void const *source, nk_u16_t *destination, nk_size_t count,
                                                       nk_size_t padded) {
    nk_u8_t const *codes = (nk_u8_t const *)source;
    for (nk_size_t channel_idx = 0; channel_idx < padded; channel_idx += 8) {
        nk_b64_vec_t codes_vec;
        if (channel_idx + 8 <= count) codes_vec.u8x8 = vld1_u8(codes + channel_idx);
        else nk_partial_load_b8x8_neon_(codes + channel_idx, &codes_vec, channel_idx < count ? count - channel_idx : 0);
        vst1q_u16(destination + channel_idx, vreinterpretq_u16_f16(nk_e4m3x8_to_f16x8_neon_(codes_vec.u8x8)));
    }
}

/** Panel max, online correction and exp2 in place for one query row's raw scores, scaled by
 *  @p scale2; returns the correction 2^(m_old − m_new) the caller applies to its output row. */
NUMKONG_INLINE nk_f32_t nk_attention_softmax_panel_neon_(nk_f32_t *scores, nk_size_t panel_length, nk_f32_t scale2,
                                                         nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_u32_t const lane_indices_u32[4] = {0, 1, 2, 3};
    uint32x4_t const tail_mask_u32x4 = vcltq_u32(vld1q_u32(lane_indices_u32), vdupq_n_u32(panel_length % 4));
    nk_size_t const tail_start = panel_length - panel_length % 4;
    float32x4_t const scale2_f32x4 = vdupq_n_f32(scale2);
    float32x4_t const lowest_f32x4 = vdupq_n_f32(NUMKONG_F32_MIN);
    float32x4_t max_f32x4 = lowest_f32x4;
    nk_size_t position_idx = 0;
    for (; position_idx < tail_start; position_idx += 4)
        max_f32x4 = vmaxq_f32(max_f32x4, vmulq_f32(vld1q_f32(scores + position_idx), scale2_f32x4));
    nk_b128_vec_t tail_vec;
    nk_partial_load_b32x4_neon_(scores + tail_start, &tail_vec, panel_length - tail_start);
    max_f32x4 = vmaxq_f32(max_f32x4, vbslq_f32(tail_mask_u32x4, vmulq_f32(tail_vec.f32x4, scale2_f32x4), lowest_f32x4));
    nk_f32_t const panel_max2 = vmaxvq_f32(max_f32x4);
    nk_f32_t const new_max2 = *running_max2 > panel_max2 ? *running_max2 : panel_max2;
    nk_f32_t const correction = vgetq_lane_f32(nk_exp2_f32x4_neon_(vdupq_n_f32(*running_max2 - new_max2)), 0);
    *running_max2 = new_max2;

    float32x4_t const max2_f32x4 = vdupq_n_f32(new_max2);
    float32x4_t sum_f32x4 = vdupq_n_f32(0);
    for (position_idx = 0; position_idx < tail_start; position_idx += 4) {
        float32x4_t const weights_f32x4 = nk_exp2_f32x4_neon_(
            vsubq_f32(vmulq_f32(vld1q_f32(scores + position_idx), scale2_f32x4), max2_f32x4));
        sum_f32x4 = vaddq_f32(sum_f32x4, weights_f32x4);
        vst1q_f32(scores + position_idx, weights_f32x4);
    }
    // The masked tail keeps the vector exp2 end-to-end
    tail_vec.f32x4 = vreinterpretq_f32_u32(vandq_u32(
        vreinterpretq_u32_f32(nk_exp2_f32x4_neon_(vsubq_f32(vmulq_f32(tail_vec.f32x4, scale2_f32x4), max2_f32x4))),
        tail_mask_u32x4));
    sum_f32x4 = vaddq_f32(sum_f32x4, tail_vec.f32x4);
    nk_partial_store_b32x4_neon_(&tail_vec, scores + tail_start, panel_length - tail_start);
    *running_sum = *running_sum * correction + vaddvq_f32(sum_f32x4);
    return correction;
}

NUMKONG_INLINE void nk_attention_zero_row_neon_(nk_f32_t *output_row, nk_size_t depth_padded) {
    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
        vst1q_f32(output_row + channel_idx, vdupq_n_f32(0));
}

NUMKONG_INLINE void nk_attention_scale_row_neon_(nk_f32_t *output_row, nk_size_t depth_padded, nk_f32_t factor) {
    float32x4_t const factor_f32x4 = vdupq_n_f32(factor);
    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
        vst1q_f32(output_row + channel_idx, vmulq_f32(vld1q_f32(output_row + channel_idx), factor_f32x4));
}

/** Writes @p depth channels of @p output_row, padded to a multiple of 4 and scaled by @p factor, to
 *  @p destination. */
NUMKONG_INLINE void nk_attention_store_row_neon_(nk_f32_t *destination, nk_f32_t const *output_row, nk_size_t depth,
                                                 nk_f32_t factor) {
    float32x4_t const factor_f32x4 = vdupq_n_f32(factor);
    nk_size_t channel_idx = 0;
    for (; channel_idx + 4 <= depth; channel_idx += 4)
        vst1q_f32(destination + channel_idx, vmulq_f32(vld1q_f32(output_row + channel_idx), factor_f32x4));
    if (channel_idx == depth) return;
    nk_b128_vec_t output_vec;
    output_vec.f32x4 = vmulq_f32(vld1q_f32(output_row + channel_idx), factor_f32x4);
    nk_partial_store_b32x4_neon_(&output_vec, destination + channel_idx, depth - channel_idx);
}

/** Scores of one panel of BF16 keys against the widened query, four KV rows in flight. */
NUMKONG_INLINE void nk_attention_scores_panel_bf16_neon_(nk_f32_t const *query_row, nk_f32_t *scores,
                                                         nk_byte_t const *keys_rows, nk_size_t panel_length,
                                                         nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        nk_u16_t const *keys_row0 = (nk_u16_t const *)(keys_rows + (position_idx + 0) * plane_row_bytes);
        nk_u16_t const *keys_row1 = (nk_u16_t const *)(keys_rows + (position_idx + 1) * plane_row_bytes);
        nk_u16_t const *keys_row2 = (nk_u16_t const *)(keys_rows + (position_idx + 2) * plane_row_bytes);
        nk_u16_t const *keys_row3 = (nk_u16_t const *)(keys_rows + (position_idx + 3) * plane_row_bytes);
        float32x4_t sum0_f32x4 = vdupq_n_f32(0), sum1_f32x4 = vdupq_n_f32(0);
        float32x4_t sum2_f32x4 = vdupq_n_f32(0), sum3_f32x4 = vdupq_n_f32(0);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            float32x4_t const query_low_f32x4 = vld1q_f32(query_row + channel_idx);
            float32x4_t const query_high_f32x4 = vld1q_f32(query_row + channel_idx + 4);
            uint16x8_t const keys0_u16x8 = vld1q_u16(keys_row0 + channel_idx);
            uint16x8_t const keys1_u16x8 = vld1q_u16(keys_row1 + channel_idx);
            uint16x8_t const keys2_u16x8 = vld1q_u16(keys_row2 + channel_idx);
            uint16x8_t const keys3_u16x8 = vld1q_u16(keys_row3 + channel_idx);
            sum0_f32x4 = vfmaq_f32(sum0_f32x4, query_low_f32x4,
                                   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(keys0_u16x8), 16)));
            sum1_f32x4 = vfmaq_f32(sum1_f32x4, query_low_f32x4,
                                   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(keys1_u16x8), 16)));
            sum2_f32x4 = vfmaq_f32(sum2_f32x4, query_low_f32x4,
                                   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(keys2_u16x8), 16)));
            sum3_f32x4 = vfmaq_f32(sum3_f32x4, query_low_f32x4,
                                   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(keys3_u16x8), 16)));
            sum0_f32x4 = vfmaq_f32(sum0_f32x4, query_high_f32x4,
                                   vreinterpretq_f32_u32(vshll_high_n_u16(keys0_u16x8, 16)));
            sum1_f32x4 = vfmaq_f32(sum1_f32x4, query_high_f32x4,
                                   vreinterpretq_f32_u32(vshll_high_n_u16(keys1_u16x8, 16)));
            sum2_f32x4 = vfmaq_f32(sum2_f32x4, query_high_f32x4,
                                   vreinterpretq_f32_u32(vshll_high_n_u16(keys2_u16x8, 16)));
            sum3_f32x4 = vfmaq_f32(sum3_f32x4, query_high_f32x4,
                                   vreinterpretq_f32_u32(vshll_high_n_u16(keys3_u16x8, 16)));
        }
        vst1q_f32(scores + position_idx,
                  vpaddq_f32(vpaddq_f32(sum0_f32x4, sum1_f32x4), vpaddq_f32(sum2_f32x4, sum3_f32x4)));
    }
    for (; position_idx < panel_length; position_idx++) {
        nk_u16_t const *keys_row = (nk_u16_t const *)(keys_rows + position_idx * plane_row_bytes);
        float32x4_t sum_f32x4 = vdupq_n_f32(0);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            uint16x8_t const keys_u16x8 = vld1q_u16(keys_row + channel_idx);
            sum_f32x4 = vfmaq_f32(sum_f32x4, vld1q_f32(query_row + channel_idx),
                                  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(keys_u16x8), 16)));
            sum_f32x4 = vfmaq_f32(sum_f32x4, vld1q_f32(query_row + channel_idx + 4),
                                  vreinterpretq_f32_u32(vshll_high_n_u16(keys_u16x8, 16)));
        }
        scores[position_idx] = vaddvq_f32(sum_f32x4);
    }
}

/** Scores of one panel of F16 keys against the widened query, four KV rows in flight. */
NUMKONG_INLINE void nk_attention_scores_panel_f16_neon_(nk_f32_t const *query_row, nk_f32_t *scores,
                                                        char const *keys_rows, nk_size_t panel_length,
                                                        nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        nk_u16_t const *keys_row0 = (nk_u16_t const *)(keys_rows + (position_idx + 0) * plane_row_bytes);
        nk_u16_t const *keys_row1 = (nk_u16_t const *)(keys_rows + (position_idx + 1) * plane_row_bytes);
        nk_u16_t const *keys_row2 = (nk_u16_t const *)(keys_rows + (position_idx + 2) * plane_row_bytes);
        nk_u16_t const *keys_row3 = (nk_u16_t const *)(keys_rows + (position_idx + 3) * plane_row_bytes);
        float32x4_t sum0_f32x4 = vdupq_n_f32(0), sum1_f32x4 = vdupq_n_f32(0);
        float32x4_t sum2_f32x4 = vdupq_n_f32(0), sum3_f32x4 = vdupq_n_f32(0);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            float32x4_t const query_low_f32x4 = vld1q_f32(query_row + channel_idx);
            float32x4_t const query_high_f32x4 = vld1q_f32(query_row + channel_idx + 4);
            float16x8_t const keys0_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row0 + channel_idx));
            float16x8_t const keys1_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row1 + channel_idx));
            float16x8_t const keys2_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row2 + channel_idx));
            float16x8_t const keys3_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row3 + channel_idx));
            sum0_f32x4 = vfmaq_f32(sum0_f32x4, query_low_f32x4, vcvt_f32_f16(vget_low_f16(keys0_f16x8)));
            sum1_f32x4 = vfmaq_f32(sum1_f32x4, query_low_f32x4, vcvt_f32_f16(vget_low_f16(keys1_f16x8)));
            sum2_f32x4 = vfmaq_f32(sum2_f32x4, query_low_f32x4, vcvt_f32_f16(vget_low_f16(keys2_f16x8)));
            sum3_f32x4 = vfmaq_f32(sum3_f32x4, query_low_f32x4, vcvt_f32_f16(vget_low_f16(keys3_f16x8)));
            sum0_f32x4 = vfmaq_f32(sum0_f32x4, query_high_f32x4, vcvt_high_f32_f16(keys0_f16x8));
            sum1_f32x4 = vfmaq_f32(sum1_f32x4, query_high_f32x4, vcvt_high_f32_f16(keys1_f16x8));
            sum2_f32x4 = vfmaq_f32(sum2_f32x4, query_high_f32x4, vcvt_high_f32_f16(keys2_f16x8));
            sum3_f32x4 = vfmaq_f32(sum3_f32x4, query_high_f32x4, vcvt_high_f32_f16(keys3_f16x8));
        }
        vst1q_f32(scores + position_idx,
                  vpaddq_f32(vpaddq_f32(sum0_f32x4, sum1_f32x4), vpaddq_f32(sum2_f32x4, sum3_f32x4)));
    }
    for (; position_idx < panel_length; position_idx++) {
        nk_u16_t const *keys_row = (nk_u16_t const *)(keys_rows + position_idx * plane_row_bytes);
        float32x4_t sum_f32x4 = vdupq_n_f32(0);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            float16x8_t const keys_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row + channel_idx));
            sum_f32x4 = vfmaq_f32(sum_f32x4, vld1q_f32(query_row + channel_idx),
                                  vcvt_f32_f16(vget_low_f16(keys_f16x8)));
            sum_f32x4 = vfmaq_f32(sum_f32x4, vld1q_f32(query_row + channel_idx + 4), vcvt_high_f32_f16(keys_f16x8));
        }
        scores[position_idx] = vaddvq_f32(sum_f32x4);
    }
}

/** Adds the panel's weights times its BF16 V rows into @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_bf16_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                         nk_byte_t const *values_rows, nk_size_t panel_length,
                                                         nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = vdupq_n_f32(weights[position_idx]);
        nk_u16_t const *values_row = (nk_u16_t const *)(values_rows + position_idx * plane_row_bytes);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            uint16x8_t const values_u16x8 = vld1q_u16(values_row + channel_idx);
            vst1q_f32(output_row + channel_idx,
                      vfmaq_f32(vld1q_f32(output_row + channel_idx), weight_f32x4,
                                vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(values_u16x8), 16))));
            vst1q_f32(output_row + channel_idx + 4,
                      vfmaq_f32(vld1q_f32(output_row + channel_idx + 4), weight_f32x4,
                                vreinterpretq_f32_u32(vshll_high_n_u16(values_u16x8, 16))));
        }
    }
}

/** Adds the panel's weights times its F16 V rows into @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_f16_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                        char const *values_rows, nk_size_t panel_length,
                                                        nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = vdupq_n_f32(weights[position_idx]);
        nk_u16_t const *values_row = (nk_u16_t const *)(values_rows + position_idx * plane_row_bytes);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            float16x8_t const values_f16x8 = vreinterpretq_f16_u16(vld1q_u16(values_row + channel_idx));
            vst1q_f32(output_row + channel_idx, vfmaq_f32(vld1q_f32(output_row + channel_idx), weight_f32x4,
                                                          vcvt_f32_f16(vget_low_f16(values_f16x8))));
            vst1q_f32(output_row + channel_idx + 4, vfmaq_f32(vld1q_f32(output_row + channel_idx + 4), weight_f32x4,
                                                              vcvt_high_f32_f16(values_f16x8)));
        }
    }
}

/** Exact I32 scores of one panel of I8 keys against the query, four KV rows in flight. */
NUMKONG_INLINE void nk_attention_scores_panel_i8_neon_(nk_i8_t const *query_row, nk_i32_t *scores,
                                                       char const *keys_rows, nk_size_t panel_length,
                                                       nk_size_t depth_padded) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        int8_t const *keys_row0 = (int8_t const *)(keys_rows + (position_idx + 0) * depth_padded);
        int8_t const *keys_row1 = (int8_t const *)(keys_rows + (position_idx + 1) * depth_padded);
        int8_t const *keys_row2 = (int8_t const *)(keys_rows + (position_idx + 2) * depth_padded);
        int8_t const *keys_row3 = (int8_t const *)(keys_rows + (position_idx + 3) * depth_padded);
        int32x4_t sum0_i32x4 = vdupq_n_s32(0), sum1_i32x4 = vdupq_n_s32(0);
        int32x4_t sum2_i32x4 = vdupq_n_s32(0), sum3_i32x4 = vdupq_n_s32(0);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 16) {
            int8x16_t const query_i8x16 = vld1q_s8((int8_t const *)query_row + channel_idx);
            int8x16_t const keys0_i8x16 = vld1q_s8(keys_row0 + channel_idx);
            int8x16_t const keys1_i8x16 = vld1q_s8(keys_row1 + channel_idx);
            int8x16_t const keys2_i8x16 = vld1q_s8(keys_row2 + channel_idx);
            int8x16_t const keys3_i8x16 = vld1q_s8(keys_row3 + channel_idx);
            // Each I16 product holds at most 2^14, so the pairwise sums widen before they add
            sum0_i32x4 = vpadalq_s16(sum0_i32x4, vmull_s8(vget_low_s8(query_i8x16), vget_low_s8(keys0_i8x16)));
            sum1_i32x4 = vpadalq_s16(sum1_i32x4, vmull_s8(vget_low_s8(query_i8x16), vget_low_s8(keys1_i8x16)));
            sum2_i32x4 = vpadalq_s16(sum2_i32x4, vmull_s8(vget_low_s8(query_i8x16), vget_low_s8(keys2_i8x16)));
            sum3_i32x4 = vpadalq_s16(sum3_i32x4, vmull_s8(vget_low_s8(query_i8x16), vget_low_s8(keys3_i8x16)));
            sum0_i32x4 = vpadalq_s16(sum0_i32x4, vmull_high_s8(query_i8x16, keys0_i8x16));
            sum1_i32x4 = vpadalq_s16(sum1_i32x4, vmull_high_s8(query_i8x16, keys1_i8x16));
            sum2_i32x4 = vpadalq_s16(sum2_i32x4, vmull_high_s8(query_i8x16, keys2_i8x16));
            sum3_i32x4 = vpadalq_s16(sum3_i32x4, vmull_high_s8(query_i8x16, keys3_i8x16));
        }
        vst1q_s32(scores + position_idx,
                  vpaddq_s32(vpaddq_s32(sum0_i32x4, sum1_i32x4), vpaddq_s32(sum2_i32x4, sum3_i32x4)));
    }
    for (; position_idx < panel_length; position_idx++) {
        int8_t const *keys_row = (int8_t const *)(keys_rows + position_idx * depth_padded);
        int32x4_t sum_i32x4 = vdupq_n_s32(0);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 16) {
            int8x16_t const query_i8x16 = vld1q_s8((int8_t const *)query_row + channel_idx);
            int8x16_t const keys_i8x16 = vld1q_s8(keys_row + channel_idx);
            sum_i32x4 = vpadalq_s16(sum_i32x4, vmull_s8(vget_low_s8(query_i8x16), vget_low_s8(keys_i8x16)));
            sum_i32x4 = vpadalq_s16(sum_i32x4, vmull_high_s8(query_i8x16, keys_i8x16));
        }
        scores[position_idx] = vaddvq_s32(sum_i32x4);
    }
}

/**
 *  @brief Integer panel softmax for one I8 query row, in place of its exact I32 scores.
 *
 *  Weights quantize to trunc(2^(s₂ − m₂) · 255 + 0.5) like the whole I8 family, through the Q15
 *  @p scale_fixed and the @p delta_floor below which every weight is zero. Returns the correction
 *  2^(m_old − m_new) the caller applies to its output row.
 */
NUMKONG_INLINE nk_f32_t nk_attention_softmax_panel_i8_neon_(nk_i32_t *scores, nk_size_t panel_length, nk_f32_t scale2,
                                                            nk_i32_t scale_fixed, nk_i32_t delta_floor,
                                                            nk_i32_t *running_max, nk_f32_t *running_sum) {
    nk_u32_t const lane_indices_u32[4] = {0, 1, 2, 3};
    uint32x4_t const tail_mask_u32x4 = vcltq_u32(vld1q_u32(lane_indices_u32), vdupq_n_u32(panel_length % 4));
    nk_size_t const tail_start = panel_length - panel_length % 4;
    int32x4_t const lowest_i32x4 = vdupq_n_s32(NUMKONG_I32_MIN);
    int32x4_t max_i32x4 = lowest_i32x4;
    nk_size_t position_idx = 0;
    for (; position_idx < tail_start; position_idx += 4)
        max_i32x4 = vmaxq_s32(max_i32x4, vld1q_s32(scores + position_idx));
    nk_b128_vec_t tail_vec;
    nk_partial_load_b32x4_neon_(scores + tail_start, &tail_vec, panel_length - tail_start);
    max_i32x4 = vmaxq_s32(max_i32x4, vbslq_s32(tail_mask_u32x4, tail_vec.i32x4, lowest_i32x4));
    nk_i32_t const panel_max = vmaxvq_s32(max_i32x4);
    nk_i32_t const new_max = *running_max > panel_max ? *running_max : panel_max;
    nk_f32_t const correction = vgetq_lane_f32(
        nk_exp2_f32x4_neon_(vdupq_n_f32(((nk_f32_t)*running_max - (nk_f32_t)new_max) * scale2)), 0);
    *running_max = new_max;

    int32x4_t const new_max_i32x4 = vdupq_n_s32(new_max);
    int32x4_t const scale_fixed_i32x4 = vdupq_n_s32(scale_fixed);
    int32x4_t const delta_floor_i32x4 = vdupq_n_s32(delta_floor);
    uint32x4_t sum_u32x4 = vdupq_n_u32(0); // weights are U8 over at most 512 positions
    for (position_idx = 0; position_idx < tail_start; position_idx += 4) {
        int32x4_t const delta_i32x4 = vmaxq_s32(vsubq_s32(vld1q_s32(scores + position_idx), new_max_i32x4),
                                                delta_floor_i32x4);
        int32x4_t const weights_i32x4 = nk_exp2_u8_i32x4_neon_(vmulq_s32(delta_i32x4, scale_fixed_i32x4));
        sum_u32x4 = vaddq_u32(sum_u32x4, vreinterpretq_u32_s32(weights_i32x4));
        vst1q_s32(scores + position_idx, weights_i32x4);
    }
    int32x4_t const delta_i32x4 = vmaxq_s32(vsubq_s32(tail_vec.i32x4, new_max_i32x4), delta_floor_i32x4);
    tail_vec.u32x4 = vandq_u32(vreinterpretq_u32_s32(nk_exp2_u8_i32x4_neon_(vmulq_s32(delta_i32x4, scale_fixed_i32x4))),
                               tail_mask_u32x4);
    sum_u32x4 = vaddq_u32(sum_u32x4, tail_vec.u32x4);
    nk_partial_store_b32x4_neon_(&tail_vec, scores + tail_start, panel_length - tail_start);
    *running_sum = *running_sum * correction + (nk_f32_t)vaddvq_u32(sum_u32x4);
    return correction;
}

/** Adds the panel's U8 weights times its I8 V rows into the exact I32 @p totals: each panel total
 *  stays under 512 · 255 · 128 < 2^24, so it converts to F32 exactly. */
NUMKONG_INLINE void nk_attention_weighted_sum_i8_neon_(nk_i32_t *totals, nk_i32_t const *weights,
                                                       char const *values_rows, nk_size_t panel_length,
                                                       nk_size_t depth_padded) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_i16_t const weight = (nk_i16_t)weights[position_idx];
        if (weight == 0) continue; // U8 softmax weights are sparse
        int8_t const *values_row = (int8_t const *)(values_rows + position_idx * depth_padded);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 16) {
            int8x16_t const values_i8x16 = vld1q_s8(values_row + channel_idx);
            int16x8_t const values_low_i16x8 = vmovl_s8(vget_low_s8(values_i8x16));
            int16x8_t const values_high_i16x8 = vmovl_high_s8(values_i8x16);
            nk_i32_t *totals_chunk = totals + channel_idx;
            vst1q_s32(totals_chunk, vmlal_n_s16(vld1q_s32(totals_chunk), vget_low_s16(values_low_i16x8), weight));
            vst1q_s32(totals_chunk + 4, vmlal_high_n_s16(vld1q_s32(totals_chunk + 4), values_low_i16x8, weight));
            vst1q_s32(totals_chunk + 8,
                      vmlal_n_s16(vld1q_s32(totals_chunk + 8), vget_low_s16(values_high_i16x8), weight));
            vst1q_s32(totals_chunk + 12, vmlal_high_n_s16(vld1q_s32(totals_chunk + 12), values_high_i16x8, weight));
        }
    }
}

/** Whether @p value is a normal F32, so a power of two folds into it without rounding. */
NUMKONG_INLINE int nk_attention_normal_f32_neon_(nk_f32_t value) {
    nk_fui32_t bits;
    bits.f = value;
    nk_u32_t const biased = (bits.u >> 23) & 0xFF;
    return biased != 0 && biased != 0xFF;
}

/** Narrows @p count F32 values, a multiple of 8, that BF16 holds exactly into @p destination. */
NUMKONG_INLINE void nk_attention_narrow_bf16_neon_(nk_f32_t const *source, nk_u16_t *destination, nk_size_t count) {
    for (nk_size_t channel_idx = 0; channel_idx < count; channel_idx += 8) {
        uint32x4_t const low_u32x4 = vreinterpretq_u32_f32(vld1q_f32(source + channel_idx));
        uint32x4_t const high_u32x4 = vreinterpretq_u32_f32(vld1q_f32(source + channel_idx + 4));
        vst1q_u16(destination + channel_idx, vcombine_u16(vshrn_n_u32(low_u32x4, 16), vshrn_n_u32(high_u32x4, 16)));
    }
}

/** Writes @p depth channels of @p output_row times @p factor and 2 to the power @p exponent to
 *  @p destination, folding the power of two into one multiplier while that stays normal. */
NUMKONG_INLINE void nk_attention_store_row_scaled_neon_(nk_f32_t *destination, nk_f32_t const *output_row,
                                                        nk_size_t depth, nk_f32_t factor, nk_i32_t exponent) {
    nk_f32_t const folded = nk_scale_f32_serial_(factor, exponent);
    if (factor == 0 || nk_attention_normal_f32_neon_(folded)) {
        nk_attention_store_row_neon_(destination, output_row, depth, folded);
        return;
    }
    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
        destination[channel_idx] = nk_scale_f32_serial_(output_row[channel_idx] * factor, exponent);
}

/** Decodes an NVFP4 row of @p depth elements, a multiple of 16, times their UE4M3 block scales
 *  into @p destination, exactly in F16, taking the products in F32. */
NUMKONG_INLINE void nk_attention_nvfp4_row_to_f16_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                        nk_u16_t *destination, nk_size_t depth) {
    // E2M1 magnitudes as the high bytes of their F16 encodings, whose low bytes are all zero
    nk_u8_t const high_bytes_u8[16] = {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46,
                                       0x80, 0xB8, 0xBC, 0xBE, 0xC0, 0xC2, 0xC4, 0xC6};
    uint8x16_t const high_bytes_u8x16 = vld1q_u8(high_bytes_u8);
    for (nk_size_t block = 0; block * 16 < depth; block++) {
        uint8x8_t const codes_u8x8 = vld1_u8(codes + block * 8);
        // Even elements sit in the high nibbles
        uint8x8x2_t const nibbles_u8x8x2 = vzip_u8(vshr_n_u8(codes_u8x8, 4), vand_u8(codes_u8x8, vdup_n_u8(0x0F)));
        uint8x16_t const elements_u8x16 = vqtbl1q_u8(high_bytes_u8x16,
                                                     vcombine_u8(nibbles_u8x8x2.val[0], nibbles_u8x8x2.val[1]));
        nk_e4m3_t const scale_code = (nk_e4m3_t)(scales[block] & 0x7F);
        nk_f32_t scale;
        nk_e4m3_to_f32_serial_(&scale_code, &scale);
        float16x8_t const low_f16x8 = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(elements_u8x16), 8));
        float16x8_t const high_f16x8 = vreinterpretq_f16_u16(vshll_high_n_u8(elements_u8x16, 8));
        float16x4_t const first_f16x4 = vcvt_f16_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(low_f16x8)), scale));
        float16x4_t const third_f16x4 = vcvt_f16_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(high_f16x8)), scale));
        vst1q_u16(destination + block * 16, vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                                first_f16x4, vmulq_n_f32(vcvt_high_f32_f16(low_f16x8), scale))));
        vst1q_u16(destination + block * 16 + 8, vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                                    third_f16x4, vmulq_n_f32(vcvt_high_f32_f16(high_f16x8), scale))));
    }
}

/** NVFP4 packing core over exact F16 planes and both tensor scales, recording @p capability. */
NUMKONG_INLINE void nk_attention_pack_nvfp4_neon_(nk_nvfp4_cref_t const *keys, nk_nvfp4_cref_t const *values,
                                                  nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                                  void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_capability_t capability) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, padded_row_bytes, capability);
    if (tasks_begin == 0) {
        nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)key_value_packed;
        header->key_tensor_scale = nk_cross_tensor_scale_serial_(keys->tensor_scale);
        header->value_tensor_scale = nk_cross_tensor_scale_serial_(values->tensor_scale);
    }
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const key_scales_stride = key_stride / 8, value_scales_stride = value_stride / 8;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                padded_row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_bytes = slot_positions * padded_row_bytes;
        char *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
        char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, padded_row_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, padded_row_bytes);
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_size_t const position = position_first + position_idx;
            nk_attention_nvfp4_row_to_f16_neon_(
                (nk_u8_t const *)keys->elements + position * key_stride + key_value_head_idx * depth / 2,
                (nk_u8_t const *)keys->scales + position * key_scales_stride + key_value_head_idx * depth / 16,
                (nk_u16_t *)(keys_plane + position_idx * padded_row_bytes), depth);
            nk_attention_nvfp4_row_to_f16_neon_(
                (nk_u8_t const *)values->elements + position * value_stride + key_value_head_idx * depth / 2,
                (nk_u8_t const *)values->scales + position * value_scales_stride + key_value_head_idx * depth / 16,
                (nk_u16_t *)(values_plane + position_idx * padded_row_bytes), depth);
        }
    }
}

/** Rebases an MXFP4 row of @p depth elements under @p base into F32 @p row, as
 *  @c nk_attention_load_mxfp4_serial_ does per element. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp4_neon_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                        nk_i32_t base, nk_f32_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        row[index] = nk_attention_load_mxfp4_serial_(codes, scales, index, base);
}

/** Writes rows @p begin to @p end of a BF16 MXFP4 plane at exponent entry @p exponent from the
 *  plane's source rows, as @c nk_attention_plane_rows_mxfp4_serial_ does into F32: rebased elements
 *  carry at most four significant bits within 2⁻⁷⁴ … 2⁴⁷, which BF16 holds exactly. */
NUMKONG_INLINE void nk_attention_plane_rows_mxfp4_neon_(nk_u8_t const *sources, nk_size_t slot_positions,
                                                        nk_size_t begin, nk_size_t end, nk_size_t depth,
                                                        nk_i8_t exponent, nk_u16_t *plane) {
    nk_size_t const blocks = depth / 32, codes_bytes = depth / 2;
    nk_u8_t const *scales = sources + slot_positions * codes_bytes;
    nk_i32_t const base = nk_attention_plane_base_serial_(exponent);
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    for (nk_size_t position_idx = begin; position_idx < end; position_idx++) {
        nk_u8_t const *row_codes = sources + position_idx * codes_bytes, *row_scales = scales + position_idx * blocks;
        nk_u16_t *row = plane + position_idx * depth;
        if (exponent == nk_attention_raw_plane_k)
            nk_attention_raw_row_serial_(row_codes, codes_bytes, row_scales, blocks, depth * sizeof(nk_bf16_t), row);
        else {
            nk_attention_rebase_row_mxfp4_neon_(row_codes, row_scales, depth, base, rebased);
            nk_attention_narrow_bf16_neon_(rebased, row, depth);
        }
    }
}

/** MXFP4 packing core over BF16 planes, @c nk_attention_pack_mxfp4_serial_ otherwise, recording
 *  @p capability. */
NUMKONG_INLINE void nk_attention_pack_mxfp4_neon_(nk_mxfp4_cref_t const *keys, nk_mxfp4_cref_t const *values,
                                                  nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                                  void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_capability_t capability) {
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth / 2, blocks = depth / 32;
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, row_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_size_t const sources_offset = exponents_offset + plane_exponents_size;
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp4_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const first_position = key_offsets[segment_idx];
            nk_u16_t *plane = (nk_u16_t *)(payload_base + payload_offset) + plane_index * slot_positions * depth;
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, segment_idx,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + first_position * stride + key_value_head_idx * codes_bytes,
                (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                    key_value_head_idx * blocks,
                stride, 0, position_count, slot_positions, codes_bytes, blocks, sources);
            nk_attention_pack_zero_rows_serial_(sources, position_count, slot_positions, codes_bytes);
            nk_attention_pack_zero_rows_serial_(sources + slot_positions * codes_bytes, position_count, slot_positions,
                                                blocks);
            nk_attention_plane_rows_mxfp4_neon_(sources, slot_positions, 0, position_count, depth, exponent, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, row_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = exponent;
        }
    }
}

/** MXFP4 append core over BF16 planes, as @c nk_attention_append_mxfp4_serial_ appends into F32
 *  ones: new rows into each plane's source rows, and the plane rewritten from them when its
 *  exponent entry moves. */
NUMKONG_INLINE void nk_attention_append_mxfp4_neon_(nk_mxfp4_cref_t const *keys, nk_mxfp4_cref_t const *values,
                                                    nk_u32_t const *append_counts, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth / 2, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const sources_offset = exponents_offset +
                                     nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp4_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u16_t *plane = (nk_u16_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, task.segment,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.length, task.rows, task.slot_positions, codes_bytes, blocks, sources);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            nk_size_t const begin = exponent == *entry ? task.length : 0;
            nk_attention_plane_rows_mxfp4_neon_(sources, task.slot_positions, begin, end, depth, exponent, plane);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Base-2 scores of one panel of MXFP4 keys through @c nk_attention_score_mxfp4_serial_, for raw
 *  key planes and query rows past the window, widening rebased BF16 key rows into F32
 *  @p key_scratch first. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp4_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                          nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                          nk_i8_t key_exponent, nk_size_t panel_length, nk_size_t depth,
                                                          nk_f32_t scale2, nk_f32_t *key_scratch) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *key_row = (nk_u8_t const *)keys_rows + position_idx * depth * sizeof(nk_bf16_t);
        if (key_exponent != nk_attention_raw_plane_k) {
            nk_attention_widen_bf16_neon_(key_row, key_scratch, depth, depth);
            key_row = (nk_u8_t const *)key_scratch;
        }
        scores[position_idx] = nk_attention_score_mxfp4_serial_(query_codes, query_scales, key_row, key_exponent, depth,
                                                                scale2);
    }
}

/** Adds the panel's weights times its raw MXFP4 V rows, decoded as
 *  @c nk_attention_plane_mxfp4_serial_ does, into @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp4_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                              nk_byte_t const *values_rows, nk_size_t panel_length,
                                                              nk_size_t depth) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *value_row = (nk_u8_t const *)values_rows + position_idx * depth * sizeof(nk_bf16_t);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += weights[position_idx] *
                                       nk_attention_plane_mxfp4_serial_(value_row, nk_attention_raw_plane_k, depth,
                                                                        channel_idx);
    }
}

/** Folds keys @p key_begin up to @p key_end of an MXFP4 plane pair into @p output_row a panel at a
 *  time: scores, the online softmax over @p running_max2 and @p running_sum, then the values. */
NUMKONG_INLINE void nk_attention_panels_mxfp4_neon_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_f32_t *rebased, nk_byte_t const *keys_plane,
    nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent,
    int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2, nk_size_t depth, nk_size_t row_bytes,
    nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neon_(rebased, scores, keys_rows, panel_length, depth, row_bytes);
        else
            nk_attention_scores_exact_mxfp4_neon_(query_row_codes, query_row_scales, scores, keys_rows, key_exponent,
                                                  panel_length, depth, scale2, rebased);
        nk_f32_t const correction = nk_attention_softmax_panel_neon_(
            scores, panel_length, rebased_scores ? rebased_scale2 : 1, running_max2, running_sum);
        nk_attention_scale_row_neon_(output_row, depth, correction);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_weighted_sum_bf16_neon_(output_row, scores, values_rows, panel_length, depth, row_bytes);
        else nk_attention_weighted_sum_raw_mxfp4_neon_(output_row, scores, values_rows, panel_length, depth);
    }
}

/** @c nk_attention_rebase_row_mxfp4_neon_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp6e2m3_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t depth, nk_i32_t base, nk_f32_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        row[index] = nk_attention_load_mxfp6e2m3_serial_(codes, scales, index, base);
}

/** @c nk_attention_plane_rows_mxfp4_neon_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_plane_rows_mxfp6e2m3_neon_(nk_u8_t const *sources, nk_size_t slot_positions,
                                                            nk_size_t begin, nk_size_t end, nk_size_t depth,
                                                            nk_i8_t exponent, nk_u16_t *plane) {
    nk_size_t const blocks = depth / 32, codes_bytes = depth;
    nk_u8_t const *scales = sources + slot_positions * codes_bytes;
    nk_i32_t const base = nk_attention_plane_base_serial_(exponent);
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    for (nk_size_t position_idx = begin; position_idx < end; position_idx++) {
        nk_u8_t const *row_codes = sources + position_idx * codes_bytes, *row_scales = scales + position_idx * blocks;
        nk_u16_t *row = plane + position_idx * depth;
        if (exponent == nk_attention_raw_plane_k)
            nk_attention_raw_row_serial_(row_codes, codes_bytes, row_scales, blocks, depth * sizeof(nk_bf16_t), row);
        else {
            nk_attention_rebase_row_mxfp6e2m3_neon_(row_codes, row_scales, depth, base, rebased);
            nk_attention_narrow_bf16_neon_(rebased, row, depth);
        }
    }
}

/** @c nk_attention_pack_mxfp4_neon_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_pack_mxfp6e2m3_neon_(nk_mxfp6e2m3_cref_t const *keys,
                                                      nk_mxfp6e2m3_cref_t const *values, nk_size_t key_value_head_count,
                                                      nk_size_t depth, nk_u32_t const *key_offsets,
                                                      nk_u32_t const *key_lengths, nk_size_t segment_count,
                                                      nk_size_t key_stride, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capability) {
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth, blocks = depth / 32;
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, row_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_size_t const sources_offset = exponents_offset + plane_exponents_size;
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e2m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const first_position = key_offsets[segment_idx];
            nk_u16_t *plane = (nk_u16_t *)(payload_base + payload_offset) + plane_index * slot_positions * depth;
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, segment_idx,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + first_position * stride + key_value_head_idx * codes_bytes,
                (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                    key_value_head_idx * blocks,
                stride, 0, position_count, slot_positions, codes_bytes, blocks, sources);
            nk_attention_pack_zero_rows_serial_(sources, position_count, slot_positions, codes_bytes);
            nk_attention_pack_zero_rows_serial_(sources + slot_positions * codes_bytes, position_count, slot_positions,
                                                blocks);
            nk_attention_plane_rows_mxfp6e2m3_neon_(sources, slot_positions, 0, position_count, depth, exponent, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, row_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = exponent;
        }
    }
}

/** @c nk_attention_append_mxfp4_neon_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_append_mxfp6e2m3_neon_(nk_mxfp6e2m3_cref_t const *keys,
                                                        nk_mxfp6e2m3_cref_t const *values,
                                                        nk_u32_t const *append_counts, nk_size_t key_stride,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const sources_offset = exponents_offset +
                                     nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e2m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u16_t *plane = (nk_u16_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, task.segment,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.length, task.rows, task.slot_positions, codes_bytes, blocks, sources);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            nk_size_t const begin = exponent == *entry ? task.length : 0;
            nk_attention_plane_rows_mxfp6e2m3_neon_(sources, task.slot_positions, begin, end, depth, exponent, plane);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_scores_exact_mxfp4_neon_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp6e2m3_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                              nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                              nk_i8_t key_exponent, nk_size_t panel_length,
                                                              nk_size_t depth, nk_f32_t scale2, nk_f32_t *key_scratch) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *key_row = (nk_u8_t const *)keys_rows + position_idx * depth * sizeof(nk_bf16_t);
        if (key_exponent != nk_attention_raw_plane_k) {
            nk_attention_widen_bf16_neon_(key_row, key_scratch, depth, depth);
            key_row = (nk_u8_t const *)key_scratch;
        }
        scores[position_idx] = nk_attention_score_mxfp6e2m3_serial_(query_codes, query_scales, key_row, key_exponent,
                                                                    depth, scale2);
    }
}

/** @c nk_attention_weighted_sum_raw_mxfp4_neon_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp6e2m3_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                  nk_byte_t const *values_rows, nk_size_t panel_length,
                                                                  nk_size_t depth) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *value_row = (nk_u8_t const *)values_rows + position_idx * depth * sizeof(nk_bf16_t);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += weights[position_idx] *
                                       nk_attention_plane_mxfp6e2m3_serial_(value_row, nk_attention_raw_plane_k, depth,
                                                                            channel_idx);
    }
}

/** @c nk_attention_panels_mxfp4_neon_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_panels_mxfp6e2m3_neon_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_f32_t *rebased, nk_byte_t const *keys_plane,
    nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent,
    int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2, nk_size_t depth, nk_size_t row_bytes,
    nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neon_(rebased, scores, keys_rows, panel_length, depth, row_bytes);
        else
            nk_attention_scores_exact_mxfp6e2m3_neon_(query_row_codes, query_row_scales, scores, keys_rows,
                                                      key_exponent, panel_length, depth, scale2, rebased);
        nk_f32_t const correction = nk_attention_softmax_panel_neon_(
            scores, panel_length, rebased_scores ? rebased_scale2 : 1, running_max2, running_sum);
        nk_attention_scale_row_neon_(output_row, depth, correction);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_weighted_sum_bf16_neon_(output_row, scores, values_rows, panel_length, depth, row_bytes);
        else nk_attention_weighted_sum_raw_mxfp6e2m3_neon_(output_row, scores, values_rows, panel_length, depth);
    }
}

/** @c nk_attention_rebase_row_mxfp4_neon_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp6e3m2_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t depth, nk_i32_t base, nk_f32_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        row[index] = nk_attention_load_mxfp6e3m2_serial_(codes, scales, index, base);
}

/** @c nk_attention_plane_rows_mxfp4_neon_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_plane_rows_mxfp6e3m2_neon_(nk_u8_t const *sources, nk_size_t slot_positions,
                                                            nk_size_t begin, nk_size_t end, nk_size_t depth,
                                                            nk_i8_t exponent, nk_u16_t *plane) {
    nk_size_t const blocks = depth / 32, codes_bytes = depth;
    nk_u8_t const *scales = sources + slot_positions * codes_bytes;
    nk_i32_t const base = nk_attention_plane_base_serial_(exponent);
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    for (nk_size_t position_idx = begin; position_idx < end; position_idx++) {
        nk_u8_t const *row_codes = sources + position_idx * codes_bytes, *row_scales = scales + position_idx * blocks;
        nk_u16_t *row = plane + position_idx * depth;
        if (exponent == nk_attention_raw_plane_k)
            nk_attention_raw_row_serial_(row_codes, codes_bytes, row_scales, blocks, depth * sizeof(nk_bf16_t), row);
        else {
            nk_attention_rebase_row_mxfp6e3m2_neon_(row_codes, row_scales, depth, base, rebased);
            nk_attention_narrow_bf16_neon_(rebased, row, depth);
        }
    }
}

/** @c nk_attention_pack_mxfp4_neon_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_pack_mxfp6e3m2_neon_(nk_mxfp6e3m2_cref_t const *keys,
                                                      nk_mxfp6e3m2_cref_t const *values, nk_size_t key_value_head_count,
                                                      nk_size_t depth, nk_u32_t const *key_offsets,
                                                      nk_u32_t const *key_lengths, nk_size_t segment_count,
                                                      nk_size_t key_stride, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capability) {
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth, blocks = depth / 32;
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, row_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_size_t const sources_offset = exponents_offset + plane_exponents_size;
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e3m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const first_position = key_offsets[segment_idx];
            nk_u16_t *plane = (nk_u16_t *)(payload_base + payload_offset) + plane_index * slot_positions * depth;
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, segment_idx,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + first_position * stride + key_value_head_idx * codes_bytes,
                (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                    key_value_head_idx * blocks,
                stride, 0, position_count, slot_positions, codes_bytes, blocks, sources);
            nk_attention_pack_zero_rows_serial_(sources, position_count, slot_positions, codes_bytes);
            nk_attention_pack_zero_rows_serial_(sources + slot_positions * codes_bytes, position_count, slot_positions,
                                                blocks);
            nk_attention_plane_rows_mxfp6e3m2_neon_(sources, slot_positions, 0, position_count, depth, exponent, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, row_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = exponent;
        }
    }
}

/** @c nk_attention_append_mxfp4_neon_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_append_mxfp6e3m2_neon_(nk_mxfp6e3m2_cref_t const *keys,
                                                        nk_mxfp6e3m2_cref_t const *values,
                                                        nk_u32_t const *append_counts, nk_size_t key_stride,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const sources_offset = exponents_offset +
                                     nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e3m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u16_t *plane = (nk_u16_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, task.segment,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.length, task.rows, task.slot_positions, codes_bytes, blocks, sources);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            nk_size_t const begin = exponent == *entry ? task.length : 0;
            nk_attention_plane_rows_mxfp6e3m2_neon_(sources, task.slot_positions, begin, end, depth, exponent, plane);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_scores_exact_mxfp4_neon_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp6e3m2_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                              nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                              nk_i8_t key_exponent, nk_size_t panel_length,
                                                              nk_size_t depth, nk_f32_t scale2, nk_f32_t *key_scratch) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *key_row = (nk_u8_t const *)keys_rows + position_idx * depth * sizeof(nk_bf16_t);
        if (key_exponent != nk_attention_raw_plane_k) {
            nk_attention_widen_bf16_neon_(key_row, key_scratch, depth, depth);
            key_row = (nk_u8_t const *)key_scratch;
        }
        scores[position_idx] = nk_attention_score_mxfp6e3m2_serial_(query_codes, query_scales, key_row, key_exponent,
                                                                    depth, scale2);
    }
}

/** @c nk_attention_weighted_sum_raw_mxfp4_neon_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp6e3m2_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                  nk_byte_t const *values_rows, nk_size_t panel_length,
                                                                  nk_size_t depth) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *value_row = (nk_u8_t const *)values_rows + position_idx * depth * sizeof(nk_bf16_t);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += weights[position_idx] *
                                       nk_attention_plane_mxfp6e3m2_serial_(value_row, nk_attention_raw_plane_k, depth,
                                                                            channel_idx);
    }
}

/** @c nk_attention_panels_mxfp4_neon_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_panels_mxfp6e3m2_neon_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_f32_t *rebased, nk_byte_t const *keys_plane,
    nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent,
    int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2, nk_size_t depth, nk_size_t row_bytes,
    nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neon_(rebased, scores, keys_rows, panel_length, depth, row_bytes);
        else
            nk_attention_scores_exact_mxfp6e3m2_neon_(query_row_codes, query_row_scales, scores, keys_rows,
                                                      key_exponent, panel_length, depth, scale2, rebased);
        nk_f32_t const correction = nk_attention_softmax_panel_neon_(
            scores, panel_length, rebased_scores ? rebased_scale2 : 1, running_max2, running_sum);
        nk_attention_scale_row_neon_(output_row, depth, correction);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_weighted_sum_bf16_neon_(output_row, scores, values_rows, panel_length, depth, row_bytes);
        else nk_attention_weighted_sum_raw_mxfp6e3m2_neon_(output_row, scores, values_rows, panel_length, depth);
    }
}

/** @c nk_attention_rebase_row_mxfp4_neon_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp8e4m3_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t depth, nk_i32_t base, nk_f32_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        row[index] = nk_attention_load_mxfp8e4m3_serial_(codes, scales, index, base);
}

/** @c nk_attention_plane_rows_mxfp4_neon_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_plane_rows_mxfp8e4m3_neon_(nk_u8_t const *sources, nk_size_t slot_positions,
                                                            nk_size_t begin, nk_size_t end, nk_size_t depth,
                                                            nk_i8_t exponent, nk_u16_t *plane) {
    nk_size_t const blocks = depth / 32, codes_bytes = depth;
    nk_u8_t const *scales = sources + slot_positions * codes_bytes;
    nk_i32_t const base = nk_attention_plane_base_serial_(exponent);
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    for (nk_size_t position_idx = begin; position_idx < end; position_idx++) {
        nk_u8_t const *row_codes = sources + position_idx * codes_bytes, *row_scales = scales + position_idx * blocks;
        nk_u16_t *row = plane + position_idx * depth;
        if (exponent == nk_attention_raw_plane_k)
            nk_attention_raw_row_serial_(row_codes, codes_bytes, row_scales, blocks, depth * sizeof(nk_bf16_t), row);
        else {
            nk_attention_rebase_row_mxfp8e4m3_neon_(row_codes, row_scales, depth, base, rebased);
            nk_attention_narrow_bf16_neon_(rebased, row, depth);
        }
    }
}

/** @c nk_attention_pack_mxfp4_neon_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_pack_mxfp8e4m3_neon_(nk_mxfp8e4m3_cref_t const *keys,
                                                      nk_mxfp8e4m3_cref_t const *values, nk_size_t key_value_head_count,
                                                      nk_size_t depth, nk_u32_t const *key_offsets,
                                                      nk_u32_t const *key_lengths, nk_size_t segment_count,
                                                      nk_size_t key_stride, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capability) {
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth, blocks = depth / 32;
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, row_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_size_t const sources_offset = exponents_offset + plane_exponents_size;
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e4m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const first_position = key_offsets[segment_idx];
            nk_u16_t *plane = (nk_u16_t *)(payload_base + payload_offset) + plane_index * slot_positions * depth;
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, segment_idx,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + first_position * stride + key_value_head_idx * codes_bytes,
                (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                    key_value_head_idx * blocks,
                stride, 0, position_count, slot_positions, codes_bytes, blocks, sources);
            nk_attention_pack_zero_rows_serial_(sources, position_count, slot_positions, codes_bytes);
            nk_attention_pack_zero_rows_serial_(sources + slot_positions * codes_bytes, position_count, slot_positions,
                                                blocks);
            nk_attention_plane_rows_mxfp8e4m3_neon_(sources, slot_positions, 0, position_count, depth, exponent, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, row_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = exponent;
        }
    }
}

/** @c nk_attention_append_mxfp4_neon_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_append_mxfp8e4m3_neon_(nk_mxfp8e4m3_cref_t const *keys,
                                                        nk_mxfp8e4m3_cref_t const *values,
                                                        nk_u32_t const *append_counts, nk_size_t key_stride,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const sources_offset = exponents_offset +
                                     nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e4m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u16_t *plane = (nk_u16_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, task.segment,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.length, task.rows, task.slot_positions, codes_bytes, blocks, sources);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            nk_size_t const begin = exponent == *entry ? task.length : 0;
            nk_attention_plane_rows_mxfp8e4m3_neon_(sources, task.slot_positions, begin, end, depth, exponent, plane);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_scores_exact_mxfp4_neon_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp8e4m3_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                              nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                              nk_i8_t key_exponent, nk_size_t panel_length,
                                                              nk_size_t depth, nk_f32_t scale2, nk_f32_t *key_scratch) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *key_row = (nk_u8_t const *)keys_rows + position_idx * depth * sizeof(nk_bf16_t);
        if (key_exponent != nk_attention_raw_plane_k) {
            nk_attention_widen_bf16_neon_(key_row, key_scratch, depth, depth);
            key_row = (nk_u8_t const *)key_scratch;
        }
        scores[position_idx] = nk_attention_score_mxfp8e4m3_serial_(query_codes, query_scales, key_row, key_exponent,
                                                                    depth, scale2);
    }
}

/** @c nk_attention_weighted_sum_raw_mxfp4_neon_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp8e4m3_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                  nk_byte_t const *values_rows, nk_size_t panel_length,
                                                                  nk_size_t depth) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *value_row = (nk_u8_t const *)values_rows + position_idx * depth * sizeof(nk_bf16_t);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += weights[position_idx] *
                                       nk_attention_plane_mxfp8e4m3_serial_(value_row, nk_attention_raw_plane_k, depth,
                                                                            channel_idx);
    }
}

/** @c nk_attention_panels_mxfp4_neon_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_panels_mxfp8e4m3_neon_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_f32_t *rebased, nk_byte_t const *keys_plane,
    nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent,
    int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2, nk_size_t depth, nk_size_t row_bytes,
    nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neon_(rebased, scores, keys_rows, panel_length, depth, row_bytes);
        else
            nk_attention_scores_exact_mxfp8e4m3_neon_(query_row_codes, query_row_scales, scores, keys_rows,
                                                      key_exponent, panel_length, depth, scale2, rebased);
        nk_f32_t const correction = nk_attention_softmax_panel_neon_(
            scores, panel_length, rebased_scores ? rebased_scale2 : 1, running_max2, running_sum);
        nk_attention_scale_row_neon_(output_row, depth, correction);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_weighted_sum_bf16_neon_(output_row, scores, values_rows, panel_length, depth, row_bytes);
        else nk_attention_weighted_sum_raw_mxfp8e4m3_neon_(output_row, scores, values_rows, panel_length, depth);
    }
}

/** @c nk_attention_rebase_row_mxfp4_neon_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp8e5m2_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t depth, nk_i32_t base, nk_f32_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        row[index] = nk_attention_load_mxfp8e5m2_serial_(codes, scales, index, base);
}

/** @c nk_attention_plane_rows_mxfp4_neon_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_plane_rows_mxfp8e5m2_neon_(nk_u8_t const *sources, nk_size_t slot_positions,
                                                            nk_size_t begin, nk_size_t end, nk_size_t depth,
                                                            nk_i8_t exponent, nk_u16_t *plane) {
    nk_size_t const blocks = depth / 32, codes_bytes = depth;
    nk_u8_t const *scales = sources + slot_positions * codes_bytes;
    nk_i32_t const base = nk_attention_plane_base_serial_(exponent);
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    for (nk_size_t position_idx = begin; position_idx < end; position_idx++) {
        nk_u8_t const *row_codes = sources + position_idx * codes_bytes, *row_scales = scales + position_idx * blocks;
        nk_u16_t *row = plane + position_idx * depth;
        if (exponent == nk_attention_raw_plane_k)
            nk_attention_raw_row_serial_(row_codes, codes_bytes, row_scales, blocks, depth * sizeof(nk_bf16_t), row);
        else {
            nk_attention_rebase_row_mxfp8e5m2_neon_(row_codes, row_scales, depth, base, rebased);
            nk_attention_narrow_bf16_neon_(rebased, row, depth);
        }
    }
}

/** @c nk_attention_pack_mxfp4_neon_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_pack_mxfp8e5m2_neon_(nk_mxfp8e5m2_cref_t const *keys,
                                                      nk_mxfp8e5m2_cref_t const *values, nk_size_t key_value_head_count,
                                                      nk_size_t depth, nk_u32_t const *key_offsets,
                                                      nk_u32_t const *key_lengths, nk_size_t segment_count,
                                                      nk_size_t key_stride, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_capability_t capability) {
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth, blocks = depth / 32;
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, row_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_size_t const sources_offset = exponents_offset + plane_exponents_size;
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e5m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const first_position = key_offsets[segment_idx];
            nk_u16_t *plane = (nk_u16_t *)(payload_base + payload_offset) + plane_index * slot_positions * depth;
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, segment_idx,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + first_position * stride + key_value_head_idx * codes_bytes,
                (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                    key_value_head_idx * blocks,
                stride, 0, position_count, slot_positions, codes_bytes, blocks, sources);
            nk_attention_pack_zero_rows_serial_(sources, position_count, slot_positions, codes_bytes);
            nk_attention_pack_zero_rows_serial_(sources + slot_positions * codes_bytes, position_count, slot_positions,
                                                blocks);
            nk_attention_plane_rows_mxfp8e5m2_neon_(sources, slot_positions, 0, position_count, depth, exponent, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, row_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = exponent;
        }
    }
}

/** @c nk_attention_append_mxfp4_neon_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_append_mxfp8e5m2_neon_(nk_mxfp8e5m2_cref_t const *keys,
                                                        nk_mxfp8e5m2_cref_t const *values,
                                                        nk_u32_t const *append_counts, nk_size_t key_stride,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), codes_bytes = depth, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const sources_offset = exponents_offset +
                                     nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e5m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u16_t *plane = (nk_u16_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_u8_t *sources = nk_attention_plane_sources_serial_(key_value_packed, sources_offset,
                                                                  key_value_head_count, key_offsets, task.segment,
                                                                  plane_index, codes_bytes, blocks);
            nk_i8_t const exponent = nk_attention_plane_sources_copy_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.length, task.rows, task.slot_positions, codes_bytes, blocks, sources);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            nk_size_t const begin = exponent == *entry ? task.length : 0;
            nk_attention_plane_rows_mxfp8e5m2_neon_(sources, task.slot_positions, begin, end, depth, exponent, plane);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_scores_exact_mxfp4_neon_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp8e5m2_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                              nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                              nk_i8_t key_exponent, nk_size_t panel_length,
                                                              nk_size_t depth, nk_f32_t scale2, nk_f32_t *key_scratch) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *key_row = (nk_u8_t const *)keys_rows + position_idx * depth * sizeof(nk_bf16_t);
        if (key_exponent != nk_attention_raw_plane_k) {
            nk_attention_widen_bf16_neon_(key_row, key_scratch, depth, depth);
            key_row = (nk_u8_t const *)key_scratch;
        }
        scores[position_idx] = nk_attention_score_mxfp8e5m2_serial_(query_codes, query_scales, key_row, key_exponent,
                                                                    depth, scale2);
    }
}

/** @c nk_attention_weighted_sum_raw_mxfp4_neon_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp8e5m2_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                  nk_byte_t const *values_rows, nk_size_t panel_length,
                                                                  nk_size_t depth) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const *value_row = (nk_u8_t const *)values_rows + position_idx * depth * sizeof(nk_bf16_t);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += weights[position_idx] *
                                       nk_attention_plane_mxfp8e5m2_serial_(value_row, nk_attention_raw_plane_k, depth,
                                                                            channel_idx);
    }
}

/** @c nk_attention_panels_mxfp4_neon_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_panels_mxfp8e5m2_neon_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_f32_t *rebased, nk_byte_t const *keys_plane,
    nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent,
    int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2, nk_size_t depth, nk_size_t row_bytes,
    nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neon_(rebased, scores, keys_rows, panel_length, depth, row_bytes);
        else
            nk_attention_scores_exact_mxfp8e5m2_neon_(query_row_codes, query_row_scales, scores, keys_rows,
                                                      key_exponent, panel_length, depth, scale2, rebased);
        nk_f32_t const correction = nk_attention_softmax_panel_neon_(
            scores, panel_length, rebased_scores ? rebased_scale2 : 1, running_max2, running_sum);
        nk_attention_scale_row_neon_(output_row, depth, correction);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_weighted_sum_bf16_neon_(output_row, scores, values_rows, panel_length, depth, row_bytes);
        else nk_attention_weighted_sum_raw_mxfp8e5m2_neon_(output_row, scores, values_rows, panel_length, depth);
    }
}

/** Appends rows to a NEON BF16 pack through the pack's row writer, after each segment's keys. */
NUMKONG_INLINE void nk_attention_append_bf16_neon_(nk_bf16_t const *keys, nk_bf16_t const *values,
                                                   nk_u32_t const *append_counts, nk_size_t key_stride,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8),
                    row_bytes = depth_padded * sizeof(nk_bf16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_copy_row_b16_neon_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                (nk_u16_t *)(task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_copy_row_b16_neon_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                (nk_u16_t *)(task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_neon_ for F16. */
NUMKONG_INLINE void nk_attention_append_f16_neon_(nk_f16_t const *keys, nk_f16_t const *values,
                                                  nk_u32_t const *append_counts, nk_size_t key_stride,
                                                  nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                  nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8), row_bytes = depth_padded * sizeof(nk_f16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_copy_row_b16_neon_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_f16_t),
                (nk_u16_t *)(task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_copy_row_b16_neon_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_f16_t),
                (nk_u16_t *)(task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Appends rows to a NEON E4M3 pack, each widened exactly to F16 as the pack widens them. */
NUMKONG_INLINE void nk_attention_append_e4m3_neon_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                   nk_u32_t const *append_counts, nk_size_t key_stride,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8), row_bytes = depth_padded * sizeof(nk_f16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_e4m3_row_to_f16_neon_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth,
                (nk_u16_t *)(task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_e4m3_row_to_f16_neon_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth,
                (nk_u16_t *)(task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_neon_ for I8, channels padded to 16. */
NUMKONG_INLINE void nk_attention_append_i8_neon_(nk_i8_t const *keys, nk_i8_t const *values,
                                                 nk_u32_t const *append_counts, nk_size_t key_stride,
                                                 nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                 nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16), row_bytes = depth_padded;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_copy_row_b8_neon_((nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth,
                                           (nk_u8_t *)(task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_copy_row_b8_neon_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth,
                (nk_u8_t *)(task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Appends rows to a NEON NVFP4 pack, each widened exactly to F16 under its block scales. */
NUMKONG_INLINE void nk_attention_append_nvfp4_neon_(nk_nvfp4_cref_t const *keys, nk_nvfp4_cref_t const *values,
                                                    nk_u32_t const *append_counts, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_f16_t);
    // Planes hold elements times block scales only, so new rows must share the pack's tensor scales
    nk_assert_(nk_cross_tensor_scale_serial_(keys->tensor_scale) == header->key_tensor_scale &&
               nk_cross_tensor_scale_serial_(values->tensor_scale) == header->value_tensor_scale);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_nvfp4_row_to_f16_neon_(
                (nk_u8_t const *)keys->elements + source * key_stride + task.key_value_head * depth / 2,
                (nk_u8_t const *)keys->scales + source * (key_stride / 8) + task.key_value_head * depth / 16,
                (nk_u16_t *)(task.keys_plane + position * row_bytes), depth);
            nk_attention_nvfp4_row_to_f16_neon_(
                (nk_u8_t const *)values->elements + source * value_stride + task.key_value_head * depth / 2,
                (nk_u8_t const *)values->scales + source * (value_stride / 8) + task.key_value_head * depth / 16,
                (nk_u16_t *)(task.values_plane + position * row_bytes), depth);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

#if NUMKONG_TARGET_NEON
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    // Planes keep the raw BF16 encoding, past the NEON depths in serial F32
    *bytes = depth > nk_attention_max_depth_neon_k
                 ? nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   depth * sizeof(nk_f32_t))
                 : nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_bf16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_neon(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_bf16_t const *keys,
                                                    nk_size_t key_stride, nk_bf16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_neon_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, padded_row_bytes, nk_cap_neon_k);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_serial_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return nk_success_k;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                padded_row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_bytes = slot_positions * padded_row_bytes;
        char *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
        char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, padded_row_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, padded_row_bytes);
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            char const *keys_row = (char const *)keys + (position_first + position_idx) * key_stride +
                                   key_value_head_idx * depth * sizeof(nk_bf16_t);
            char const *values_row = (char const *)values + (position_first + position_idx) * value_stride +
                                     key_value_head_idx * depth * sizeof(nk_bf16_t);
            nk_attention_copy_row_b16_neon_(keys_row, (nk_u16_t *)(keys_plane + position_idx * padded_row_bytes), depth,
                                            depth_padded);
            nk_attention_copy_row_b16_neon_(values_row, (nk_u16_t *)(values_plane + position_idx * padded_row_bytes),
                                            depth, depth_padded);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_bf16_t const *keys, nk_size_t key_stride,
                                                      nk_bf16_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_bf16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_bf16_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_bf16_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * plane_row_bytes;
            nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                          (head_idx / head_group_size) * plane_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_attention_widen_bf16_neon_((nk_byte_t const *)queries + (query_first + row_idx) * query_stride +
                                                  head_idx * depth * sizeof(nk_bf16_t),
                                              query_row, depth, depth_padded);
                nk_attention_zero_row_neon_(output_row, depth_padded);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_bf16_neon_(query_row, scores, keys_plane + panel_start * plane_row_bytes,
                                                         panel_length, depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, panel_length, scale2,
                                                                                 &running_max2, &running_sum);
                    nk_attention_scale_row_neon_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_bf16_neon_(output_row, scores,
                                                         values_plane + panel_start * plane_row_bytes, panel_length,
                                                         depth_padded, plane_row_bytes);
                }

                nk_size_t const token = query_first + row_idx;
                nk_attention_store_row_neon_(output + token * output_stride_floats + head_idx * depth, output_row,
                                             depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_f16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    // Planes keep the raw F16 encoding, past the NEON depths in serial F32
    *bytes = depth > nk_attention_max_depth_neon_k
                 ? nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   depth * sizeof(nk_f32_t))
                 : nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_f16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_neon(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_f16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                   nk_f16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_f16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                      segment_count, key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                      nk_cap_neon_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, padded_row_bytes, nk_cap_neon_k);
    nk_byte_t *payload_base = (nk_byte_t *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                              nk_attention_pack_directory_size_serial_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return nk_success_k;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                padded_row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_bytes = slot_positions * padded_row_bytes;
        nk_byte_t *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
        nk_byte_t *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, padded_row_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, padded_row_bytes);
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_byte_t const *keys_row = (nk_byte_t const *)keys + (position_first + position_idx) * key_stride +
                                        key_value_head_idx * depth * sizeof(nk_f16_t);
            nk_byte_t const *values_row = (nk_byte_t const *)values + (position_first + position_idx) * value_stride +
                                          key_value_head_idx * depth * sizeof(nk_f16_t);
            nk_attention_copy_row_b16_neon_(keys_row, (nk_u16_t *)(keys_plane + position_idx * padded_row_bytes), depth,
                                            depth_padded);
            nk_attention_copy_row_b16_neon_(values_row, (nk_u16_t *)(values_plane + position_idx * padded_row_bytes),
                                            depth, depth_padded);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_f16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_f16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                        tasks_begin, tasks_end);
    else
        nk_attention_append_f16_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_f16_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_f16_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_f16_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                        key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                        band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * plane_row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                     (head_idx / head_group_size) * plane_bytes;
            char const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_attention_widen_f16_neon_((char const *)queries + (query_first + row_idx) * query_stride +
                                                 head_idx * depth * sizeof(nk_f16_t),
                                             query_row, depth, depth_padded);
                nk_attention_zero_row_neon_(output_row, depth_padded);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_f16_neon_(query_row, scores, keys_plane + panel_start * plane_row_bytes,
                                                        panel_length, depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, panel_length, scale2,
                                                                                 &running_max2, &running_sum);
                    nk_attention_scale_row_neon_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_f16_neon_(output_row, scores,
                                                        values_plane + panel_start * plane_row_bytes, panel_length,
                                                        depth_padded, plane_row_bytes);
                }

                nk_size_t const token = query_first + row_idx;
                nk_attention_store_row_neon_(output + token * output_stride_floats + head_idx * depth, output_row,
                                             depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    // Planes store the exact F16 widening of the E4M3 inputs, past the NEON depths in serial F32
    *bytes = depth > nk_attention_max_depth_neon_k
                 ? nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   depth * sizeof(nk_f32_t))
                 : nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_f16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_neon(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_e4m3_t const *keys,
                                                    nk_size_t key_stride, nk_e4m3_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_neon_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, padded_row_bytes, nk_cap_neon_k);
    nk_byte_t *payload_base = (nk_byte_t *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                              nk_attention_pack_directory_size_serial_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return nk_success_k;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                padded_row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_bytes = slot_positions * padded_row_bytes;
        nk_byte_t *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
        nk_byte_t *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, padded_row_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, padded_row_bytes);
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_byte_t const *keys_row = (nk_byte_t const *)keys + (position_first + position_idx) * key_stride +
                                        key_value_head_idx * depth;
            nk_byte_t const *values_row = (nk_byte_t const *)values + (position_first + position_idx) * value_stride +
                                          key_value_head_idx * depth;
            nk_attention_e4m3_row_to_f16_neon_(keys_row, (nk_u16_t *)(keys_plane + position_idx * padded_row_bytes),
                                               depth, depth_padded);
            nk_attention_e4m3_row_to_f16_neon_(values_row, (nk_u16_t *)(values_plane + position_idx * padded_row_bytes),
                                               depth, depth_padded);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_e4m3_t const *keys, nk_size_t key_stride,
                                                      nk_e4m3_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_e4m3_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * plane_row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                     (head_idx / head_group_size) * plane_bytes;
            char const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_attention_widen_e4m3_neon_(
                    (char const *)queries + (query_first + row_idx) * query_stride + head_idx * depth, query_row, depth,
                    depth_padded);
                nk_attention_zero_row_neon_(output_row, depth_padded);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_f16_neon_(query_row, scores, keys_plane + panel_start * plane_row_bytes,
                                                        panel_length, depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, panel_length, scale2,
                                                                                 &running_max2, &running_sum);
                    nk_attention_scale_row_neon_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_f16_neon_(output_row, scores,
                                                        values_plane + panel_start * plane_row_bytes, panel_length,
                                                        depth_padded, plane_row_bytes);
                }

                nk_size_t const token = query_first + row_idx;
                nk_attention_store_row_neon_(output + token * output_stride_floats + head_idx * depth, output_row,
                                             depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    // Planes keep the raw I8 rows, channels padded to the 16-byte loads
    *bytes = depth > nk_attention_max_depth_neon_k
                 ? nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, depth)
                 : nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   nk_size_round_up_to_multiple_(depth, 16));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_neon(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_i8_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                  nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                  nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_i8_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                     key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_neon_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, depth_padded, nk_cap_neon_k);
    nk_byte_t *payload_base = (nk_byte_t *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                              nk_attention_pack_directory_size_serial_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return nk_success_k;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count;
        nk_size_t const key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, depth_padded);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_bytes = slot_positions * depth_padded;
        nk_byte_t *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
        nk_byte_t *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, depth_padded);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, depth_padded);
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_byte_t const *keys_row = (nk_byte_t const *)keys + (position_first + position_idx) * key_stride +
                                        key_value_head_idx * depth;
            nk_byte_t const *values_row = (nk_byte_t const *)values + (position_first + position_idx) * value_stride +
                                          key_value_head_idx * depth;
            nk_attention_copy_row_b8_neon_(keys_row, (nk_u8_t *)(keys_plane + position_idx * depth_padded), depth,
                                           depth_padded);
            nk_attention_copy_row_b8_neon_(values_row, (nk_u8_t *)(values_plane + position_idx * depth_padded), depth,
                                           depth_padded);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_i8_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_i8_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    else
        nk_attention_append_i8_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                     tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                    nk_size_t depth, nk_u32_t const *query_offsets,
                                                    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                    nk_size_t keys_after, nk_i8_t const *queries,
                                                    nk_size_t query_stride, void const *key_value_packed,
                                                    nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_i8_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                       depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                       tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;                // softmax(x) = softmax₂(x · log₂e)
    nk_i32_t const scale_fixed = (nk_i32_t)(scale2 * 32768.0f + 0.5f); // Q15 scale for the integer exponential
    nk_i32_t const delta_floor = // the score delta below which every weight quantizes to zero (2^t · 255 + 0.5 < 1)
        scale_fixed > 0 ? -(nk_i32_t)((10u << 15) / (nk_u32_t)scale_fixed) - 1 : 0;
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_i8_t query_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_i32_t totals[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_i32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * depth_padded;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                     (head_idx / head_group_size) * plane_bytes;
            char const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_attention_copy_row_b8_neon_(
                    (char const *)queries + (query_first + row_idx) * query_stride + head_idx * depth,
                    (nk_u8_t *)query_row, depth, depth_padded);
                nk_attention_zero_row_neon_(output_row, depth_padded);
                nk_i32_t running_max = NUMKONG_I32_MIN;
                nk_f32_t running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_i8_neon_(query_row, scores, keys_plane + panel_start * depth_padded,
                                                       panel_length, depth_padded);
                    nk_f32_t const correction = nk_attention_softmax_panel_i8_neon_(
                        scores, panel_length, scale2, scale_fixed, delta_floor, &running_max, &running_sum);
                    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                        vst1q_s32(totals + channel_idx, vdupq_n_s32(0));
                    nk_attention_weighted_sum_i8_neon_(totals, scores, values_plane + panel_start * depth_padded,
                                                       panel_length, depth_padded);
                    float32x4_t const correction_f32x4 = vdupq_n_f32(correction);
                    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                        vst1q_f32(output_row + channel_idx,
                                  vfmaq_f32(vcvtq_f32_s32(vld1q_s32(totals + channel_idx)),
                                            vld1q_f32(output_row + channel_idx), correction_f32x4));
                }

                nk_size_t const token = query_first + row_idx;
                nk_attention_store_row_neon_(output + token * output_stride_floats + head_idx * depth, output_row,
                                             depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(
                        (nk_f32_t)running_max * scale2, running_sum / 255.0f);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    // Exact F16 products of elements and block scales, past the NEON depths in serial F32
    *bytes = depth > nk_attention_max_depth_neon_k
                 ? nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   depth * sizeof(nk_f32_t))
                 : nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_f16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_neon(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 16 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_nvfp4_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                        tasks_end, nk_cap_neon_k);
        return nk_success_k;
    }
    nk_attention_pack_nvfp4_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                  key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_neon_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_nvfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_nvfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    else
        nk_attention_append_nvfp4_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                        tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_nvfp4_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 16 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_serial_(segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 8;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(
        nk_cross_tensor_scale_serial_(queries->tensor_scale), header->key_tensor_scale);
    // The power of two folds in exactly, so scores round as serial ones do unless subnormal
    nk_f32_t const scale2 = nk_scale_f32_serial_(scale * NUMKONG_F32_LOG2E_ * factor.mantissa, factor.exponent);
    nk_size_t const panel_width = nk_attention_panel_neon_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t query_codes_f16[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t query_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * plane_row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                     (head_idx / head_group_size) * plane_bytes;
            char const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_attention_nvfp4_row_to_f16_neon_(query_codes + token * query_stride + head_idx * depth / 2,
                                                    query_scales + token * query_scales_stride + head_idx * depth / 16,
                                                    query_codes_f16, depth);
                nk_attention_widen_f16_neon_(query_codes_f16, query_row, depth, depth_padded);
                nk_attention_zero_row_neon_(output_row, depth_padded);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_f16_neon_(query_row, scores, keys_plane + panel_start * plane_row_bytes,
                                                        panel_length, depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, panel_length, scale2,
                                                                                 &running_max2, &running_sum);
                    nk_attention_scale_row_neon_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_f16_neon_(output_row, scores,
                                                        values_plane + panel_start * plane_row_bytes, panel_length,
                                                        depth_padded, plane_row_bytes);
                }

                nk_attention_store_row_neon_(output + token * output_stride_floats + head_idx * depth, output_row,
                                             depth, running_sum > 0 ? header->value_tensor_scale / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neon_k ? depth * sizeof(nk_f32_t)
                                                                       : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth / 2, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_neon(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_pack_mxfp4_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                        tasks_end, nk_cap_neon_k);
    else
        nk_attention_pack_mxfp4_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                      segment_count, key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                      nk_cap_neon_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_mxfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp4_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                        tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_neon(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_mxfp4_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 16;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    // The rebased query row, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        nk_size_t const key_value_head_idx = head_idx / head_group_size;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                          key_value_head_idx * slot_positions * row_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row_codes = query_codes + token * query_stride + head_idx * depth / 2;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * blocks;
                nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_serial_(query_row_scales, blocks, 1,
                                                                                         blocks);
                nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
                nk_f32_t const rebased_scale2 = nk_scale_f32_serial_(scale2, query_base + key_base);
                // Raw key planes, rows past the window and abnormal multipliers take the exact path
                int const rebased_scores = key_exponent != nk_attention_raw_plane_k &&
                                           query_exponent != nk_attention_raw_plane_k &&
                                           nk_attention_normal_f32_neon_(rebased_scale2);
                if (rebased_scores)
                    nk_attention_rebase_row_mxfp4_neon_(query_row_codes, query_row_scales, depth, query_base, rebased);
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp4_neon_(query_row_codes, query_row_scales, rebased, keys_plane, values_plane,
                                                key_begin, key_end, key_exponent, value_exponent, rebased_scores,
                                                rebased_scale2, scale2, depth, row_bytes, scores, output_row,
                                                &running_max2, &running_sum);

                nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                                    output_row, depth, running_sum > 0 ? 1 / running_sum : 0,
                                                    value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neon_k ? depth * sizeof(nk_f32_t)
                                                                       : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_pack_mxfp6e2m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_neon_k);
    else
        nk_attention_pack_mxfp6e2m3_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                          segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                          tasks_end, nk_cap_neon_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_mxfp6e2m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp6e2m3_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                            tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_neon(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_mxfp6e2m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    // The rebased query row, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        nk_size_t const key_value_head_idx = head_idx / head_group_size;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                          key_value_head_idx * slot_positions * row_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row_codes = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * blocks;
                nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_serial_(query_row_scales, blocks, 1,
                                                                                         blocks);
                nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
                nk_f32_t const rebased_scale2 = nk_scale_f32_serial_(scale2, query_base + key_base);
                // Raw key planes, rows past the window and abnormal multipliers take the exact path
                int const rebased_scores = key_exponent != nk_attention_raw_plane_k &&
                                           query_exponent != nk_attention_raw_plane_k &&
                                           nk_attention_normal_f32_neon_(rebased_scale2);
                if (rebased_scores)
                    nk_attention_rebase_row_mxfp6e2m3_neon_(query_row_codes, query_row_scales, depth, query_base,
                                                            rebased);
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp6e2m3_neon_(query_row_codes, query_row_scales, rebased, keys_plane,
                                                    values_plane, key_begin, key_end, key_exponent, value_exponent,
                                                    rebased_scores, rebased_scale2, scale2, depth, row_bytes, scores,
                                                    output_row, &running_max2, &running_sum);

                nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                                    output_row, depth, running_sum > 0 ? 1 / running_sum : 0,
                                                    value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neon_k ? depth * sizeof(nk_f32_t)
                                                                       : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_pack_mxfp6e3m2_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_neon_k);
    else
        nk_attention_pack_mxfp6e3m2_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                          segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                          tasks_end, nk_cap_neon_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_mxfp6e3m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp6e3m2_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                            tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_neon(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_mxfp6e3m2_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    // The rebased query row, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        nk_size_t const key_value_head_idx = head_idx / head_group_size;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                          key_value_head_idx * slot_positions * row_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row_codes = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * blocks;
                nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_serial_(query_row_scales, blocks, 1,
                                                                                         blocks);
                nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
                nk_f32_t const rebased_scale2 = nk_scale_f32_serial_(scale2, query_base + key_base);
                // Raw key planes, rows past the window and abnormal multipliers take the exact path
                int const rebased_scores = key_exponent != nk_attention_raw_plane_k &&
                                           query_exponent != nk_attention_raw_plane_k &&
                                           nk_attention_normal_f32_neon_(rebased_scale2);
                if (rebased_scores)
                    nk_attention_rebase_row_mxfp6e3m2_neon_(query_row_codes, query_row_scales, depth, query_base,
                                                            rebased);
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp6e3m2_neon_(query_row_codes, query_row_scales, rebased, keys_plane,
                                                    values_plane, key_begin, key_end, key_exponent, value_exponent,
                                                    rebased_scores, rebased_scale2, scale2, depth, row_bytes, scores,
                                                    output_row, &running_max2, &running_sum);

                nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                                    output_row, depth, running_sum > 0 ? 1 / running_sum : 0,
                                                    value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neon_k ? depth * sizeof(nk_f32_t)
                                                                       : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_pack_mxfp8e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_neon_k);
    else
        nk_attention_pack_mxfp8e4m3_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                          segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                          tasks_end, nk_cap_neon_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_mxfp8e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp8e4m3_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                            tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_neon(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_mxfp8e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    // The rebased query row, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        nk_size_t const key_value_head_idx = head_idx / head_group_size;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                          key_value_head_idx * slot_positions * row_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row_codes = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * blocks;
                nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_serial_(query_row_scales, blocks, 1,
                                                                                         blocks);
                nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
                nk_f32_t const rebased_scale2 = nk_scale_f32_serial_(scale2, query_base + key_base);
                // Raw key planes, rows past the window and abnormal multipliers take the exact path
                int const rebased_scores = key_exponent != nk_attention_raw_plane_k &&
                                           query_exponent != nk_attention_raw_plane_k &&
                                           nk_attention_normal_f32_neon_(rebased_scale2);
                if (rebased_scores)
                    nk_attention_rebase_row_mxfp8e4m3_neon_(query_row_codes, query_row_scales, depth, query_base,
                                                            rebased);
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp8e4m3_neon_(query_row_codes, query_row_scales, rebased, keys_plane,
                                                    values_plane, key_begin, key_end, key_exponent, value_exponent,
                                                    rebased_scores, rebased_scale2, scale2, depth, row_bytes, scores,
                                                    output_row, &running_max2, &running_sum);

                nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                                    output_row, depth, running_sum > 0 ? 1 / running_sum : 0,
                                                    value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neon_k ? depth * sizeof(nk_f32_t)
                                                                       : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_pack_mxfp8e5m2_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_neon_k);
    else
        nk_attention_pack_mxfp8e5m2_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                          segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                          tasks_end, nk_cap_neon_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                           nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k)
        nk_attention_append_mxfp8e5m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp8e5m2_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                            tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_neon(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neon_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_packed_mxfp8e5m2_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    // The rebased query row, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neon_k];

    for (nk_size_t head_idx = 0; head_idx < head_count && tasks_begin < tasks_end; head_idx++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_idx) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_idx) / head_count;
        nk_size_t const key_value_head_idx = head_idx / head_group_size;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                          key_value_head_idx * slot_positions * row_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row_codes = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * blocks;
                nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_serial_(query_row_scales, blocks, 1,
                                                                                         blocks);
                nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
                nk_f32_t const rebased_scale2 = nk_scale_f32_serial_(scale2, query_base + key_base);
                // Raw key planes, rows past the window and abnormal multipliers take the exact path
                int const rebased_scores = key_exponent != nk_attention_raw_plane_k &&
                                           query_exponent != nk_attention_raw_plane_k &&
                                           nk_attention_normal_f32_neon_(rebased_scale2);
                if (rebased_scores)
                    nk_attention_rebase_row_mxfp8e5m2_neon_(query_row_codes, query_row_scales, depth, query_base,
                                                            rebased);
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp8e5m2_neon_(query_row_codes, query_row_scales, rebased, keys_plane,
                                                    values_plane, key_begin, key_end, key_exponent, value_exponent,
                                                    rebased_scores, rebased_scale2, scale2, depth, row_bytes, scores,
                                                    output_row, &running_max2, &running_sum);

                nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                                    output_row, depth, running_sum > 0 ? 1 / running_sum : 0,
                                                    value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_f32_neon(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                   nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t row_idx = 0; row_idx != rows; ++row_idx) {
        nk_f32_t const *cos_row = cos + row_idx * half_depth;
        nk_f32_t const *sin_row = sin + row_idx * half_depth;
        nk_f32_t const *x_row = (nk_f32_t const *)((char const *)x + row_idx * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)((char *)y + row_idx * y_stride);
        for (nk_size_t head_idx = 0; head_idx != head_count; ++head_idx) {
            nk_f32_t const *x_head = x_row + head_idx * depth;
            nk_f32_t *y_head = y_row + head_idx * depth;
            nk_size_t channel_idx = 0;
            for (; channel_idx + 4 <= half_depth; channel_idx += 4) {
                float32x4_t const low_f32x4 = vld1q_f32(x_head + channel_idx);
                float32x4_t const high_f32x4 = vld1q_f32(x_head + half_depth + channel_idx);
                float32x4_t const cos_f32x4 = vld1q_f32(cos_row + channel_idx);
                float32x4_t const sin_f32x4 = vld1q_f32(sin_row + channel_idx);
                vst1q_f32(y_head + channel_idx,
                          vsubq_f32(vmulq_f32(low_f32x4, cos_f32x4), vmulq_f32(high_f32x4, sin_f32x4)));
                vst1q_f32(y_head + half_depth + channel_idx,
                          vaddq_f32(vmulq_f32(low_f32x4, sin_f32x4), vmulq_f32(high_f32x4, cos_f32x4)));
            }
            if (channel_idx == half_depth) continue;
            nk_size_t const count = half_depth - channel_idx;
            nk_b128_vec_t low_vec, high_vec, cos_vec, sin_vec;
            nk_partial_load_b32x4_neon_(x_head + channel_idx, &low_vec, count);
            nk_partial_load_b32x4_neon_(x_head + half_depth + channel_idx, &high_vec, count);
            nk_partial_load_b32x4_neon_(cos_row + channel_idx, &cos_vec, count);
            nk_partial_load_b32x4_neon_(sin_row + channel_idx, &sin_vec, count);
            nk_b128_vec_t rotated_low_vec, rotated_high_vec;
            rotated_low_vec.f32x4 = vsubq_f32(vmulq_f32(low_vec.f32x4, cos_vec.f32x4),
                                              vmulq_f32(high_vec.f32x4, sin_vec.f32x4));
            rotated_high_vec.f32x4 = vaddq_f32(vmulq_f32(low_vec.f32x4, sin_vec.f32x4),
                                               vmulq_f32(high_vec.f32x4, cos_vec.f32x4));
            nk_partial_store_b32x4_neon_(&rotated_low_vec, y_head + channel_idx, count);
            nk_partial_store_b32x4_neon_(&rotated_high_vec, y_head + half_depth + channel_idx, count);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_bf16_neon(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_bf16_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t row_idx = 0; row_idx != rows; ++row_idx) {
        nk_f32_t const *cos_row = cos + row_idx * half_depth;
        nk_f32_t const *sin_row = sin + row_idx * half_depth;
        nk_bf16_t const *x_row = (nk_bf16_t const *)((char const *)x + row_idx * x_stride);
        nk_bf16_t *y_row = (nk_bf16_t *)((char *)y + row_idx * y_stride);
        for (nk_size_t head_idx = 0; head_idx != head_count; ++head_idx) {
            nk_bf16_t const *x_head = x_row + head_idx * depth;
            nk_bf16_t *y_head = y_row + head_idx * depth;
            nk_size_t channel_idx = 0;
            for (; channel_idx + 4 <= half_depth; channel_idx += 4) {
                float32x4_t const low_f32x4 = nk_load_bf16x4_as_f32_neon_(x_head + channel_idx);
                float32x4_t const high_f32x4 = nk_load_bf16x4_as_f32_neon_(x_head + half_depth + channel_idx);
                float32x4_t const cos_f32x4 = vld1q_f32(cos_row + channel_idx);
                float32x4_t const sin_f32x4 = vld1q_f32(sin_row + channel_idx);
                nk_store_f32x4_as_bf16_neon_(
                    y_head + channel_idx, vsubq_f32(vmulq_f32(low_f32x4, cos_f32x4), vmulq_f32(high_f32x4, sin_f32x4)));
                nk_store_f32x4_as_bf16_neon_(
                    y_head + half_depth + channel_idx,
                    vaddq_f32(vmulq_f32(low_f32x4, sin_f32x4), vmulq_f32(high_f32x4, cos_f32x4)));
            }
            if (channel_idx == half_depth) continue;
            nk_size_t const count = half_depth - channel_idx;
            nk_b64_vec_t low_vec, high_vec;
            nk_b128_vec_t cos_vec, sin_vec;
            nk_partial_load_b16x4_neon_(x_head + channel_idx, &low_vec, count);
            nk_partial_load_b16x4_neon_(x_head + half_depth + channel_idx, &high_vec, count);
            nk_partial_load_b32x4_neon_(cos_row + channel_idx, &cos_vec, count);
            nk_partial_load_b32x4_neon_(sin_row + channel_idx, &sin_vec, count);
            float32x4_t const low_f32x4 = nk_bf16x4_to_f32x4_neon_(low_vec.u16x4);
            float32x4_t const high_f32x4 = nk_bf16x4_to_f32x4_neon_(high_vec.u16x4);
            low_vec.u16x4 = nk_f32x4_to_bf16x4_neon_(
                vsubq_f32(vmulq_f32(low_f32x4, cos_vec.f32x4), vmulq_f32(high_f32x4, sin_vec.f32x4)));
            high_vec.u16x4 = nk_f32x4_to_bf16x4_neon_(
                vaddq_f32(vmulq_f32(low_f32x4, sin_vec.f32x4), vmulq_f32(high_f32x4, cos_vec.f32x4)));
            nk_partial_store_b16x4_neon_(&low_vec, y_head + channel_idx, count);
            nk_partial_store_b16x4_neon_(&high_vec, y_head + half_depth + channel_idx, count);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_e4m3_neon(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                    nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                    nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t row_idx = 0; row_idx != rows; ++row_idx) {
        nk_f32_t const *cos_row = cos + row_idx * half_depth;
        nk_f32_t const *sin_row = sin + row_idx * half_depth;
        nk_e4m3_t const *x_row = (nk_e4m3_t const *)((char const *)x + row_idx * x_stride);
        nk_e4m3_t *y_row = (nk_e4m3_t *)((char *)y + row_idx * y_stride);
        for (nk_size_t head_idx = 0; head_idx != head_count; ++head_idx) {
            nk_e4m3_t const *x_head = x_row + head_idx * depth;
            nk_e4m3_t *y_head = y_row + head_idx * depth;
            nk_size_t channel_idx = 0;
            for (; channel_idx + 4 <= half_depth; channel_idx += 4) {
                float32x4_t const low_f32x4 = nk_load_e4m3x4_as_f32_neon_(x_head + channel_idx);
                float32x4_t const high_f32x4 = nk_load_e4m3x4_as_f32_neon_(x_head + half_depth + channel_idx);
                float32x4_t const cos_f32x4 = vld1q_f32(cos_row + channel_idx);
                float32x4_t const sin_f32x4 = vld1q_f32(sin_row + channel_idx);
                nk_store_f32x4_as_e4m3_neon_(
                    y_head + channel_idx, vsubq_f32(vmulq_f32(low_f32x4, cos_f32x4), vmulq_f32(high_f32x4, sin_f32x4)));
                nk_store_f32x4_as_e4m3_neon_(
                    y_head + half_depth + channel_idx,
                    vaddq_f32(vmulq_f32(low_f32x4, sin_f32x4), vmulq_f32(high_f32x4, cos_f32x4)));
            }
            if (channel_idx == half_depth) continue;
            nk_size_t const count = half_depth - channel_idx;
            nk_b128_vec_t cos_vec, sin_vec;
            nk_b32_vec_t low_vec, high_vec;
            nk_partial_load_b8x4_neon_(x_head + channel_idx, &low_vec, count);
            nk_partial_load_b8x4_neon_(x_head + half_depth + channel_idx, &high_vec, count);
            float32x4_t const low_f32x4 = nk_e4m3x4_to_f32x4_neon_(low_vec);
            float32x4_t const high_f32x4 = nk_e4m3x4_to_f32x4_neon_(high_vec);
            nk_partial_load_b32x4_neon_(cos_row + channel_idx, &cos_vec, count);
            nk_partial_load_b32x4_neon_(sin_row + channel_idx, &sin_vec, count);
            nk_b32_vec_t const rotated_low_vec = nk_f32x4_to_e4m3x4_neon_(
                vsubq_f32(vmulq_f32(low_f32x4, cos_vec.f32x4), vmulq_f32(high_f32x4, sin_vec.f32x4)));
            nk_b32_vec_t const rotated_high_vec = nk_f32x4_to_e4m3x4_neon_(
                vaddq_f32(vmulq_f32(low_f32x4, sin_vec.f32x4), vmulq_f32(high_f32x4, cos_vec.f32x4)));
            nk_partial_store_b8x4_neon_(&rotated_low_vec, y_head + channel_idx, count);
            nk_partial_store_b8x4_neon_(&rotated_high_vec, y_head + half_depth + channel_idx, count);
        }
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_NEON

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEON_
#endif // NUMKONG_ARCH_ARM64_

#endif // NUMKONG_ATTENTION_NEON_H
