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

#include <arm_neon.h> // `float32x4_t`

#include "numkong/types.h"            // `nk_i8_t`
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`, `nk_attention_pack_directory_`
#include "numkong/cast/neon.h"        // `nk_bf16x4_to_f32x4_neon_`, `nk_e4m3x8_to_f16x8_neon_`
#include "numkong/each/neon.h"        // `nk_exp2_f32x4_neon_`, `nk_exp2_u8_i32x4_neon_`
#include "numkong/dots/neon.h"        // `nk_dots_transpose_b32x4x4_neon_`, `nk_dots_load_b32x4_neon_`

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

    /** MX key and value positions widened to BF16 at a time from their cached codes, 16 KB each
     *  at the deepest head. */
    nk_attention_mx_tile_neon_k = 32,

    /** MX query rows that reuse each widened tile. */
    nk_attention_mx_rows_neon_k = 16,

    /** NVFP4 key and value positions widened to F16 at a time, 16 KB each at the deepest head. */
    nk_attention_nvfp4_tile_neon_k = 32,

    /** NVFP4 query rows that reuse each widened tile. */
    nk_attention_nvfp4_rows_neon_k = 16,

    /** Query rows of a backward block, two halves of two registers of F32 lanes in every Sᵀ and dPᵀ
     *  tile, beside the 32 registers' key and value lanes. */
    nk_attention_backward_rows_neon_k = 16,

    /** Keys of a backward register tile, the four KV rows in flight of the forward score core. */
    nk_attention_backward_keys_neon_k = 4,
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

/** Lists into @p row_tokens and @p row_heads up to @p capacity query rows of the @p group_heads
 *  heads from @p head_first, in token-major order from token @p query_first: it reads that order
 *  from row @p cursor up to row @p cursor_end, keeps each row whose task, its token times
 *  @p head_count plus its head, lies from @p tasks_begin up to @p tasks_end, and leaves @p cursor
 *  past the last row it read. Returns how many rows it kept. */
NUMKONG_INLINE nk_size_t nk_attention_group_tasks_neon_(nk_size_t query_first, nk_size_t head_first,
                                                        nk_size_t group_heads, nk_size_t head_count,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end,
                                                        nk_size_t cursor_end, nk_size_t capacity, nk_size_t *cursor,
                                                        nk_size_t *row_tokens, nk_size_t *row_heads) {
    nk_size_t rows = 0;
    for (; *cursor < cursor_end && rows < capacity; ++*cursor) {
        nk_size_t const token = query_first + *cursor / group_heads, head = head_first + *cursor % group_heads;
        nk_size_t const task = token * head_count + head;
        if (task < tasks_begin || task >= tasks_end) continue;
        row_tokens[rows] = token, row_heads[rows] = head, rows++;
    }
    return rows;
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

/** Broadcasts @p weight rounded to BF16, as BF16 and MX attention read their softmax weights. */
NUMKONG_INLINE float32x4_t nk_attention_bf16_weight_neon_(nk_f32_t weight) {
    return nk_bf16x4_to_f32x4_neon_(nk_f32x4_to_bf16x4_neon_(vdupq_n_f32(weight)));
}

/** Broadcasts @p weight rounded to F16, as F16, E4M3 and NVFP4 attention read their softmax
 *  weights. */
NUMKONG_INLINE float32x4_t nk_attention_f16_weight_neon_(nk_f32_t weight) {
    return vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(weight)));
}

/** Adds the panel's weights, rounded to BF16, times its BF16 value rows into @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_bf16_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                         nk_byte_t const *values_rows, nk_size_t panel_length,
                                                         nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = nk_attention_bf16_weight_neon_(weights[position_idx]);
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

/** Adds the panel's weights, rounded to F16, times its F16 value rows into @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_f16_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                        nk_byte_t const *values_rows, nk_size_t panel_length,
                                                        nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = nk_attention_f16_weight_neon_(weights[position_idx]);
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

/** Writes @p positions NVFP4 rows of key and value head @p key_value_head_idx, from row
 *  @p first_position of @p keys and @p values, into planes of rows as stored: the E2M1 codes,
 *  then the UE4M3 scales. */
NUMKONG_INLINE void nk_attention_pack_rows_nvfp4_neon_(nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                       nk_size_t first_position, nk_size_t positions,
                                                       nk_size_t key_value_head_idx, nk_size_t depth,
                                                       nk_u8_t *keys_plane, nk_u8_t *values_plane) {
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 16, row_bytes = codes_bytes + blocks;
    nk_b128_vec_t bytes_vec;
    for (nk_size_t position_idx = 0; position_idx < positions; position_idx++) {
        nk_size_t const position = first_position + position_idx;
        nk_u8_t const *key_codes = (nk_u8_t const *)keys->elements + position * key_stride +
                                   key_value_head_idx * codes_bytes;
        nk_u8_t const *value_codes = (nk_u8_t const *)values->elements + position * value_stride +
                                     key_value_head_idx * codes_bytes;
        nk_u8_t const *key_scales = (nk_u8_t const *)keys->scales + position * (key_stride / 8) +
                                    key_value_head_idx * blocks;
        nk_u8_t const *value_scales = (nk_u8_t const *)values->scales + position * (value_stride / 8) +
                                      key_value_head_idx * blocks;
        nk_u8_t *key_row = keys_plane + position_idx * row_bytes, *value_row = values_plane + position_idx * row_bytes;
        for (nk_size_t byte_idx = 0; byte_idx < codes_bytes; byte_idx += 16) {
            nk_size_t const chunk = nk_min_of_two(codes_bytes - byte_idx, (nk_size_t)16);
            nk_partial_load_b8x16_neon_(key_codes + byte_idx, &bytes_vec, chunk);
            nk_partial_store_b8x16_neon_(&bytes_vec, key_row + byte_idx, chunk);
            nk_partial_load_b8x16_neon_(value_codes + byte_idx, &bytes_vec, chunk);
            nk_partial_store_b8x16_neon_(&bytes_vec, value_row + byte_idx, chunk);
        }
        for (nk_size_t block = 0; block < blocks; block += 16) {
            nk_size_t const chunk = nk_min_of_two(blocks - block, (nk_size_t)16);
            nk_partial_load_b8x16_neon_(key_scales + block, &bytes_vec, chunk);
            nk_partial_store_b8x16_neon_(&bytes_vec, key_row + codes_bytes + block, chunk);
            nk_partial_load_b8x16_neon_(value_scales + block, &bytes_vec, chunk);
            nk_partial_store_b8x16_neon_(&bytes_vec, value_row + codes_bytes + block, chunk);
        }
    }
}

/** NVFP4 packing core: key and value planes of rows as stored, zeroed past the segment's
 *  keys; the window from task 0 writes both tensor scales and the packing @p capability
 *  into the header. */
NUMKONG_INLINE void nk_attention_pack_nvfp4_neon_(nk_nvfp4_cref_t const *keys, nk_nvfp4_cref_t const *values,
                                                  nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                                  void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_capability_t capability) {
    nk_size_t const row_bytes = depth / 2 + depth / 16;
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, row_bytes, capability);
    if (tasks_begin == 0) {
        nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)key_value_packed;
        header->key_tensor_scale = nk_cross_tensor_scale_serial_(keys->tensor_scale);
        header->value_tensor_scale = nk_cross_tensor_scale_serial_(values->tensor_scale);
    }
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_idx) * row_bytes;
        nk_u8_t *keys_plane = (nk_u8_t *)payload_base + payload_offset + key_value_head_idx * plane_bytes;
        nk_u8_t *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_rows_nvfp4_neon_(keys, key_stride, values, value_stride, key_offsets[segment_idx],
                                           position_count, key_value_head_idx, depth, keys_plane, values_plane);
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count,
                                            nk_attention_pack_slot_serial_(key_offsets, segment_idx), row_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count,
                                            nk_attention_pack_slot_serial_(key_offsets, segment_idx), row_bytes);
    }
}

/** Appends NVFP4 rows to a NEON pack as stored, as @c nk_attention_pack_nvfp4_neon_ writes them. */
NUMKONG_INLINE void nk_attention_append_nvfp4_neon_(nk_nvfp4_cref_t const *keys, nk_nvfp4_cref_t const *values,
                                                    nk_u32_t const *append_counts, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const row_bytes = depth / 2 + depth / 16;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        nk_attention_pack_rows_nvfp4_neon_(keys, key_stride, values, value_stride, task.first_row, task.rows,
                                           task.key_value_head, depth,
                                           (nk_u8_t *)task.keys_plane + task.length * row_bytes,
                                           (nk_u8_t *)task.values_plane + task.length * row_bytes);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** The UE4M3 block scales of a row of @p depth elements, a multiple of 16 up to 256, as F32,
 *  subnormals included, which FCVTL keeps under FZ16. */
NUMKONG_INLINE void nk_attention_ue4m3_row_to_f32_neon_(nk_u8_t const *scales, nk_size_t depth, nk_f32_t *destination) {
    nk_b128_vec_t scales_vec;
    nk_partial_load_b8x16_neon_(scales, &scales_vec, depth / 16);
    float16x8_t const low_f16x8 = nk_ue4m3x8_to_f16x8_shifted_neon_(vget_low_u8(scales_vec.u8x16));
    float16x8_t const high_f16x8 = nk_ue4m3x8_to_f16x8_shifted_neon_(vget_high_u8(scales_vec.u8x16));
    vst1q_f32(destination + 0, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(low_f16x8)), 256));
    vst1q_f32(destination + 4, vmulq_n_f32(vcvt_high_f32_f16(low_f16x8), 256));
    vst1q_f32(destination + 8, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(high_f16x8)), 256));
    vst1q_f32(destination + 12, vmulq_n_f32(vcvt_high_f32_f16(high_f16x8), 256));
}

/** The 16 E2M1 codes of one NVFP4 block at @p codes, element 0 in the low nibble, as exact F16
 *  values, elements 0-7 first. */
NUMKONG_INLINE float16x8x2_t nk_attention_e2m1x16_to_f16x8x2_neon_(nk_u8_t const *codes) {
    // E2M1 magnitudes as the high bytes of their F16 encodings, whose low bytes are all zero
    nk_u8_t const high_bytes_u8[16] = {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46,
                                       0x80, 0xB8, 0xBC, 0xBE, 0xC0, 0xC2, 0xC4, 0xC6};
    uint8x8_t const codes_u8x8 = vld1_u8(codes);
    uint8x8x2_t const nibbles_u8x8x2 = vzip_u8(vand_u8(codes_u8x8, vdup_n_u8(0x0F)), vshr_n_u8(codes_u8x8, 4));
    uint8x16_t const elements_u8x16 = vqtbl1q_u8(vld1q_u8(high_bytes_u8),
                                                 vcombine_u8(nibbles_u8x8x2.val[0], nibbles_u8x8x2.val[1]));
    float16x8x2_t values_f16x8x2;
    values_f16x8x2.val[0] = vreinterpretq_f16_u16(vshll_n_u8(vget_low_u8(elements_u8x16), 8));
    values_f16x8x2.val[1] = vreinterpretq_f16_u16(vshll_high_n_u8(elements_u8x16, 8));
    return values_f16x8x2;
}

/** Decodes an NVFP4 row of @p depth elements, a multiple of 16 up to 256, times their UE4M3 block
 *  scales into F32 @p destination, exactly. */
NUMKONG_INLINE void nk_attention_nvfp4_row_to_f32_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                        nk_f32_t *destination, nk_size_t depth) {
    nk_align_(16) nk_f32_t block_scales[16];
    nk_attention_ue4m3_row_to_f32_neon_(scales, depth, block_scales);
    for (nk_size_t block = 0; block * 16 < depth; block++) {
        float16x8x2_t const values_f16x8x2 = nk_attention_e2m1x16_to_f16x8x2_neon_(codes + block * 8);
        nk_f32_t *block_values = destination + block * 16;
        vst1q_f32(block_values + 0,
                  vmulq_n_f32(vcvt_f32_f16(vget_low_f16(values_f16x8x2.val[0])), block_scales[block]));
        vst1q_f32(block_values + 4, vmulq_n_f32(vcvt_high_f32_f16(values_f16x8x2.val[0]), block_scales[block]));
        vst1q_f32(block_values + 8,
                  vmulq_n_f32(vcvt_f32_f16(vget_low_f16(values_f16x8x2.val[1])), block_scales[block]));
        vst1q_f32(block_values + 12, vmulq_n_f32(vcvt_high_f32_f16(values_f16x8x2.val[1]), block_scales[block]));
    }
}

/** Scores of the panel's F32 key rows, @p depth apart, against @p query_row, four keys
 *  at a time. */
NUMKONG_INLINE void nk_attention_scores_panel_f32_neon_(nk_f32_t const *query_row, nk_f32_t *scores,
                                                        nk_f32_t const *keys_rows, nk_size_t panel_length,
                                                        nk_size_t depth) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        nk_f32_t const *keys_row0 = keys_rows + (position_idx + 0) * depth;
        nk_f32_t const *keys_row1 = keys_rows + (position_idx + 1) * depth;
        nk_f32_t const *keys_row2 = keys_rows + (position_idx + 2) * depth;
        nk_f32_t const *keys_row3 = keys_rows + (position_idx + 3) * depth;
        float32x4_t sum0_f32x4 = vdupq_n_f32(0), sum1_f32x4 = vdupq_n_f32(0);
        float32x4_t sum2_f32x4 = vdupq_n_f32(0), sum3_f32x4 = vdupq_n_f32(0);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx += 4) {
            float32x4_t const query_f32x4 = vld1q_f32(query_row + channel_idx);
            sum0_f32x4 = vfmaq_f32(sum0_f32x4, query_f32x4, vld1q_f32(keys_row0 + channel_idx));
            sum1_f32x4 = vfmaq_f32(sum1_f32x4, query_f32x4, vld1q_f32(keys_row1 + channel_idx));
            sum2_f32x4 = vfmaq_f32(sum2_f32x4, query_f32x4, vld1q_f32(keys_row2 + channel_idx));
            sum3_f32x4 = vfmaq_f32(sum3_f32x4, query_f32x4, vld1q_f32(keys_row3 + channel_idx));
        }
        vst1q_f32(scores + position_idx,
                  vpaddq_f32(vpaddq_f32(sum0_f32x4, sum1_f32x4), vpaddq_f32(sum2_f32x4, sum3_f32x4)));
    }
    for (; position_idx < panel_length; position_idx++) {
        nk_f32_t const *keys_row = keys_rows + position_idx * depth;
        float32x4_t sum_f32x4 = vdupq_n_f32(0);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx += 4)
            sum_f32x4 = vfmaq_f32(sum_f32x4, vld1q_f32(query_row + channel_idx), vld1q_f32(keys_row + channel_idx));
        scores[position_idx] = vaddvq_f32(sum_f32x4);
    }
}

/** Adds the panel's weights, rounded to F16 as NVFP4 attention reads them, times its F32 value
 *  rows, @p depth apart, into @p output_row, four positions per pass in position order, so each
 *  output loads and stores once per pass. */
NUMKONG_INLINE void nk_attention_weighted_sum_f32_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                        nk_f32_t const *values_rows, nk_size_t panel_length,
                                                        nk_size_t depth) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        nk_f32_t const *values_row0 = values_rows + (position_idx + 0) * depth;
        nk_f32_t const *values_row1 = values_rows + (position_idx + 1) * depth;
        nk_f32_t const *values_row2 = values_rows + (position_idx + 2) * depth;
        nk_f32_t const *values_row3 = values_rows + (position_idx + 3) * depth;
        float32x4_t const weights_f32x4 = vcvt_f32_f16(vcvt_f16_f32(vld1q_f32(weights + position_idx)));
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx += 4) {
            float32x4_t output_f32x4 = vld1q_f32(output_row + channel_idx);
            output_f32x4 = vfmaq_laneq_f32(output_f32x4, vld1q_f32(values_row0 + channel_idx), weights_f32x4, 0);
            output_f32x4 = vfmaq_laneq_f32(output_f32x4, vld1q_f32(values_row1 + channel_idx), weights_f32x4, 1);
            output_f32x4 = vfmaq_laneq_f32(output_f32x4, vld1q_f32(values_row2 + channel_idx), weights_f32x4, 2);
            output_f32x4 = vfmaq_laneq_f32(output_f32x4, vld1q_f32(values_row3 + channel_idx), weights_f32x4, 3);
            vst1q_f32(output_row + channel_idx, output_f32x4);
        }
    }
    for (; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = nk_attention_f16_weight_neon_(weights[position_idx]);
        nk_f32_t const *values_row = values_rows + position_idx * depth;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx += 4)
            vst1q_f32(output_row + channel_idx, vfmaq_f32(vld1q_f32(output_row + channel_idx), weight_f32x4,
                                                          vld1q_f32(values_row + channel_idx)));
    }
}

/** The 32 E2M1 codes of one MX block at @p codes as exact F16 values in element order. */
NUMKONG_INLINE void nk_attention_e2m1x32_to_f16x8x4_neon_(nk_u8_t const *codes, float16x8_t *values_f16x8) {
    float16x8x2_t const first_f16x8x2 = nk_attention_e2m1x16_to_f16x8x2_neon_(codes);
    float16x8x2_t const second_f16x8x2 = nk_attention_e2m1x16_to_f16x8x2_neon_(codes + 8);
    values_f16x8[0] = first_f16x8x2.val[0], values_f16x8[1] = first_f16x8x2.val[1];
    values_f16x8[2] = second_f16x8x2.val[0], values_f16x8[3] = second_f16x8x2.val[1];
}

/** @copydoc nk_attention_e2m1x32_to_f16x8x4_neon_ */
NUMKONG_INLINE void nk_attention_e2m3x32_to_f16x8x4_neon_(nk_u8_t const *codes, float16x8_t *values_f16x8) {
    for (nk_size_t part = 0; part != 4; ++part)
        values_f16x8[part] = nk_e2m3x8_to_f16x8_neon_(vld1_u8(codes + part * 8));
}

/** @copydoc nk_attention_e2m1x32_to_f16x8x4_neon_ */
NUMKONG_INLINE void nk_attention_e3m2x32_to_f16x8x4_neon_(nk_u8_t const *codes, float16x8_t *values_f16x8) {
    for (nk_size_t part = 0; part != 4; ++part)
        values_f16x8[part] = nk_e3m2x8_to_f16x8_neon_(vld1_u8(codes + part * 8));
}

/** @copydoc nk_attention_e2m1x32_to_f16x8x4_neon_ */
NUMKONG_INLINE void nk_attention_e4m3x32_to_f16x8x4_neon_(nk_u8_t const *codes, float16x8_t *values_f16x8) {
    for (nk_size_t part = 0; part != 4; ++part)
        values_f16x8[part] = nk_e4m3x8_to_f16x8_neon_(vld1_u8(codes + part * 8));
}

/** @copydoc nk_attention_e2m1x32_to_f16x8x4_neon_ */
NUMKONG_INLINE void nk_attention_e5m2x32_to_f16x8x4_neon_(nk_u8_t const *codes, float16x8_t *values_f16x8) {
    for (nk_size_t part = 0; part != 4; ++part)
        values_f16x8[part] = nk_e5m2x8_to_f16x8_neon_(vld1_u8(codes + part * 8));
}

/** Stores one decoded block of 32 @p values_f16x8 times @p scale_f32x4 as F32 at @p destination. */
NUMKONG_INLINE void nk_attention_store_block_f32_neon_(float16x8_t const *values_f16x8, float32x4_t scale_f32x4,
                                                       nk_f32_t *destination) {
    for (nk_size_t part = 0; part != 4; ++part) {
        vst1q_f32(destination + part * 8, vmulq_f32(vcvt_f32_f16(vget_low_f16(values_f16x8[part])), scale_f32x4));
        vst1q_f32(destination + part * 8 + 4, vmulq_f32(vcvt_high_f32_f16(values_f16x8[part]), scale_f32x4));
    }
}

/** Stores one decoded block of 32 @p values_f16x8 times @p scale_f32x4 as BF16 by truncation, exact
 *  as rebased elements carry at most four significant bits inside the plane window. */
NUMKONG_INLINE void nk_attention_store_block_bf16_neon_(float16x8_t const *values_f16x8, float32x4_t scale_f32x4,
                                                        nk_u16_t *destination) {
    for (nk_size_t part = 0; part != 4; ++part) {
        float32x4_t const low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(values_f16x8[part])), scale_f32x4);
        float32x4_t const high_f32x4 = vmulq_f32(vcvt_high_f32_f16(values_f16x8[part]), scale_f32x4);
        vst1q_u16(destination + part * 8, vcombine_u16(vshrn_n_u32(vreinterpretq_u32_f32(low_f32x4), 16),
                                                       vshrn_n_u32(vreinterpretq_u32_f32(high_f32x4), 16)));
    }
}

/** Adds @p weight_f32x4 times one decoded block of 32 @p values_f16x8 times @p scale_f32x4 into
 *  @p output, each element rounded to F32 before the weight applies. */
NUMKONG_INLINE void nk_attention_add_block_neon_(float16x8_t const *values_f16x8, float32x4_t scale_f32x4,
                                                 float32x4_t weight_f32x4, nk_f32_t *output) {
    for (nk_size_t part = 0; part != 4; ++part) {
        float32x4_t const low_f32x4 = vmulq_f32(vcvt_f32_f16(vget_low_f16(values_f16x8[part])), scale_f32x4);
        float32x4_t const high_f32x4 = vmulq_f32(vcvt_high_f32_f16(values_f16x8[part]), scale_f32x4);
        vst1q_f32(output + part * 8, vfmaq_laneq_f32(vld1q_f32(output + part * 8), low_f32x4, weight_f32x4, 0));
        vst1q_f32(output + part * 8 + 4,
                  vfmaq_laneq_f32(vld1q_f32(output + part * 8 + 4), high_f32x4, weight_f32x4, 0));
    }
}

/** Rebases an MXFP4 row of @p depth elements under @p base into F32 @p row, as
 *  @c nk_attention_load_mxfp4_serial_ does per element. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp4_neon_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                        nk_i32_t base, nk_f32_t *row) {
    float16x8_t values_f16x8[4];
    for (nk_size_t block = 0; block * 32 < depth; block++) {
        nk_attention_e2m1x32_to_f16x8x4_neon_(codes + block * 16, values_f16x8);
        nk_attention_store_block_f32_neon_(
            values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)), row + block * 32);
    }
}

/** Base-2 scores of one panel of cached MXFP4 key rows, @p row_bytes apart, through
 *  @c nk_attention_score_mxfp4_serial_, for raw key planes and query rows past the window. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp4_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                          nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                          nk_i8_t key_exponent, nk_size_t panel_length, nk_size_t depth,
                                                          nk_f32_t scale2, nk_size_t row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++)
        scores[position_idx] = nk_attention_score_mxfp4_serial_(
            query_codes, query_scales, keys_rows + position_idx * row_bytes, key_exponent, depth, scale2);
}

/** Adds into @p output_row the panel's weights, rounded to BF16, times its cached MXFP4 value rows,
 *  @p row_bytes apart, decoded as @c nk_attention_plane_mxfp4_serial_ does at @p value_exponent. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp4_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                              nk_byte_t const *values_rows, nk_i8_t value_exponent,
                                                              nk_size_t panel_length, nk_size_t depth,
                                                              nk_size_t row_bytes) {
    nk_i32_t const base = nk_attention_plane_base_serial_(value_exponent);
    float16x8_t values_f16x8[4];
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = nk_attention_bf16_weight_neon_(weights[position_idx]);
        nk_u8_t const *codes = (nk_u8_t const *)values_rows + position_idx * row_bytes, *scales = codes + depth / 2;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e2m1x32_to_f16x8x4_neon_(codes + block * 16, values_f16x8);
            nk_attention_add_block_neon_(values_f16x8,
                                         vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                         weight_f32x4, output_row + block * 32);
        }
    }
}

/** Widens @p count cached MXFP4 rows, @p row_bytes apart, under @p base into BF16 rows of
 *  @p depth: each block decodes to F16, takes its rebased scale in F32, and narrows by truncation,
 *  exact as rebased elements carry at most four significant bits inside the plane window. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp4_neon_(nk_byte_t const *rows, nk_size_t row_bytes, nk_size_t count,
                                                        nk_size_t depth, nk_i32_t base, nk_u16_t *destination) {
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < count; row++) {
        nk_u8_t const *codes = (nk_u8_t const *)rows + row * row_bytes, *scales = codes + depth / 2;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e2m1x32_to_f16x8x4_neon_(codes + block * 16, values_f16x8);
            nk_attention_store_block_bf16_neon_(values_f16x8,
                                                vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                                destination + row * depth + block * 32);
        }
    }
}

/** Prepares the @p group_rows MXFP4 query rows of @p row_tokens and @p row_heads against a key
 *  plane at @p key_exponent: each row's codes and scales, its rebased score multiplier, whether it
 *  scores rebased, its rebased F32 row into @p rebased or, given @p query_rows, its BF16 narrowing
 *  there, its zeroed output and softmax state, and its band of keys at @p position_offset past its
 *  token. Returns whether any row scores rebased, with the keys any row sees from
 *  @p group_key_begin to @p group_key_end. */
NUMKONG_INLINE int nk_attention_group_rows_mxfp4_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads, nk_size_t group_rows,
    nk_i8_t key_exponent, nk_i32_t key_base, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_u8_t const **query_row_codes, nk_u8_t const **query_row_scales,
    nk_f32_t *rebased_scale2, int *rebased_scores, nk_f32_t (*rebased)[nk_attention_max_depth_neon_k],
    nk_u16_t (*query_rows)[nk_attention_max_depth_neon_k], nk_f32_t (*output_rows)[nk_attention_max_depth_neon_k],
    nk_f32_t *running_max2, nk_f32_t *running_sum, nk_size_t *key_begins, nk_size_t *key_ends,
    nk_size_t *group_key_begin, nk_size_t *group_key_end) {
    nk_size_t const blocks = depth / 32;
    int group_rebased = 0;
    *group_key_begin = position_count, *group_key_end = 0;
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        query_row_codes[group_row] = query_codes + token * query_stride + head_idx * depth / 2;
        query_row_scales[group_row] = query_scales + token * query_scales_stride + head_idx * blocks;
        nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_(query_row_scales[group_row], blocks, 1,
                                                                          blocks);
        nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
        rebased_scale2[group_row] = nk_scale_f32_serial_(scale2, query_base + key_base);
        // Raw key planes, rows past the window and abnormal multipliers score exactly
        rebased_scores[group_row] = key_exponent != nk_attention_raw_plane_k &&
                                    query_exponent != nk_attention_raw_plane_k &&
                                    nk_attention_normal_f32_neon_(rebased_scale2[group_row]);
        if (rebased_scores[group_row])
            nk_attention_rebase_row_mxfp4_neon_(query_row_codes[group_row], query_row_scales[group_row], depth,
                                                query_base, rebased[query_rows ? 0 : group_row]);
        if (rebased_scores[group_row] && query_rows)
            nk_attention_narrow_bf16_neon_(rebased[0], query_rows[group_row], depth);
        group_rebased |= rebased_scores[group_row];
        nk_attention_zero_row_neon_(output_rows[group_row], depth);
        running_max2[group_row] = NUMKONG_F32_MIN, running_sum[group_row] = 0;
        nk_diagonal_band_row_range_(band, position_offset + (nk_i64_t)token, position_count, &key_begins[group_row],
                                    &key_ends[group_row]);
        if (key_begins[group_row] >= key_ends[group_row]) continue;
        *group_key_begin = nk_min_of_two(*group_key_begin, key_begins[group_row]);
        *group_key_end = nk_max_of_two(*group_key_end, key_ends[group_row]);
    }
    return group_rebased;
}

/** Folds one widened tile of a cached MXFP4 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp4_neon_(
    nk_f32_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neon_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth), length,
                                             depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp4_neon_(query_row_codes, query_row_scales, scores, keys_rows + offset * row_bytes,
                                              key_exponent, length, depth, scale2, row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neon_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                             length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp4_neon_(output_row, scores, values_rows + offset * row_bytes, value_exponent,
                                                  length, depth, row_bytes);
}

/** @c nk_attention_rebase_row_mxfp4_neon_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp6e2m3_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t depth, nk_i32_t base, nk_f32_t *row) {
    float16x8_t values_f16x8[4];
    for (nk_size_t block = 0; block * 32 < depth; block++) {
        nk_attention_e2m3x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
        nk_attention_store_block_f32_neon_(
            values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)), row + block * 32);
    }
}

/** Base-2 scores of one panel of cached MXFP6 E2M3 key rows, @p row_bytes apart, through
 *  @c nk_attention_score_mxfp6e2m3_serial_, for raw key planes and query rows past the window. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp6e2m3_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                              nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                              nk_i8_t key_exponent, nk_size_t panel_length,
                                                              nk_size_t depth, nk_f32_t scale2, nk_size_t row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++)
        scores[position_idx] = nk_attention_score_mxfp6e2m3_serial_(
            query_codes, query_scales, keys_rows + position_idx * row_bytes, key_exponent, depth, scale2);
}

/** Adds into @p output_row the panel's weights, rounded to BF16, times its cached MXFP6 E2M3
 *  value rows, @p row_bytes apart, as @c nk_attention_plane_mxfp6e2m3_serial_ decodes them at
 *  @p value_exponent, one plane entry for every row. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp6e2m3_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                  nk_byte_t const *values_rows, nk_i8_t value_exponent,
                                                                  nk_size_t panel_length, nk_size_t depth,
                                                                  nk_size_t row_bytes) {
    nk_i32_t const base = nk_attention_plane_base_serial_(value_exponent);
    float16x8_t values_f16x8[4];
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = nk_attention_bf16_weight_neon_(weights[position_idx]);
        nk_u8_t const *codes = (nk_u8_t const *)values_rows + position_idx * row_bytes, *scales = codes + depth;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e2m3x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
            nk_attention_add_block_neon_(values_f16x8,
                                         vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                         weight_f32x4, output_row + block * 32);
        }
    }
}

/** Widens @p count cached MXFP6 E2M3 rows, @p row_bytes apart, under @p base into BF16 rows of
 *  @p depth: each block decodes to F16, takes its rebased scale in F32, and narrows by truncation,
 *  exact as rebased elements carry at most four significant bits inside the plane window. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp6e2m3_neon_(nk_byte_t const *rows, nk_size_t row_bytes, nk_size_t count,
                                                            nk_size_t depth, nk_i32_t base, nk_u16_t *destination) {
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < count; row++) {
        nk_u8_t const *codes = (nk_u8_t const *)rows + row * row_bytes, *scales = codes + depth;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e2m3x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
            nk_attention_store_block_bf16_neon_(values_f16x8,
                                                vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                                destination + row * depth + block * 32);
        }
    }
}

/** Prepares the @p group_rows MXFP6E2M3 query rows of @p row_tokens and @p row_heads against a key
 *  plane at @p key_exponent: each row's codes and scales, its rebased score multiplier, whether it
 *  scores rebased, its rebased F32 row into @p rebased or, given @p query_rows, its BF16 narrowing
 *  there, its zeroed output and softmax state, and its band of keys at @p position_offset past its
 *  token. Returns whether any row scores rebased, with the keys any row sees from
 *  @p group_key_begin to @p group_key_end. */
NUMKONG_INLINE int nk_attention_group_rows_mxfp6e2m3_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads, nk_size_t group_rows,
    nk_i8_t key_exponent, nk_i32_t key_base, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_u8_t const **query_row_codes, nk_u8_t const **query_row_scales,
    nk_f32_t *rebased_scale2, int *rebased_scores, nk_f32_t (*rebased)[nk_attention_max_depth_neon_k],
    nk_u16_t (*query_rows)[nk_attention_max_depth_neon_k], nk_f32_t (*output_rows)[nk_attention_max_depth_neon_k],
    nk_f32_t *running_max2, nk_f32_t *running_sum, nk_size_t *key_begins, nk_size_t *key_ends,
    nk_size_t *group_key_begin, nk_size_t *group_key_end) {
    nk_size_t const blocks = depth / 32;
    int group_rebased = 0;
    *group_key_begin = position_count, *group_key_end = 0;
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        query_row_codes[group_row] = query_codes + token * query_stride + head_idx * depth;
        query_row_scales[group_row] = query_scales + token * query_scales_stride + head_idx * blocks;
        nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_(query_row_scales[group_row], blocks, 1,
                                                                          blocks);
        nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
        rebased_scale2[group_row] = nk_scale_f32_serial_(scale2, query_base + key_base);
        // Raw key planes, rows past the window and abnormal multipliers score exactly
        rebased_scores[group_row] = key_exponent != nk_attention_raw_plane_k &&
                                    query_exponent != nk_attention_raw_plane_k &&
                                    nk_attention_normal_f32_neon_(rebased_scale2[group_row]);
        if (rebased_scores[group_row])
            nk_attention_rebase_row_mxfp6e2m3_neon_(query_row_codes[group_row], query_row_scales[group_row], depth,
                                                    query_base, rebased[query_rows ? 0 : group_row]);
        if (rebased_scores[group_row] && query_rows)
            nk_attention_narrow_bf16_neon_(rebased[0], query_rows[group_row], depth);
        group_rebased |= rebased_scores[group_row];
        nk_attention_zero_row_neon_(output_rows[group_row], depth);
        running_max2[group_row] = NUMKONG_F32_MIN, running_sum[group_row] = 0;
        nk_diagonal_band_row_range_(band, position_offset + (nk_i64_t)token, position_count, &key_begins[group_row],
                                    &key_ends[group_row]);
        if (key_begins[group_row] >= key_ends[group_row]) continue;
        *group_key_begin = nk_min_of_two(*group_key_begin, key_begins[group_row]);
        *group_key_end = nk_max_of_two(*group_key_end, key_ends[group_row]);
    }
    return group_rebased;
}

/** Folds one widened tile of a cached MXFP6E2M3 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp6e2m3_neon_(
    nk_f32_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neon_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth), length,
                                             depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp6e2m3_neon_(query_row_codes, query_row_scales, scores,
                                                  keys_rows + offset * row_bytes, key_exponent, length, depth, scale2,
                                                  row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neon_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                             length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp6e2m3_neon_(output_row, scores, values_rows + offset * row_bytes,
                                                      value_exponent, length, depth, row_bytes);
}

/** @c nk_attention_rebase_row_mxfp4_neon_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp6e3m2_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t depth, nk_i32_t base, nk_f32_t *row) {
    float16x8_t values_f16x8[4];
    for (nk_size_t block = 0; block * 32 < depth; block++) {
        nk_attention_e3m2x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
        nk_attention_store_block_f32_neon_(
            values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)), row + block * 32);
    }
}

/** Base-2 scores of one panel of cached MXFP6 E3M2 key rows, @p row_bytes apart, through
 *  @c nk_attention_score_mxfp6e3m2_serial_, for raw key planes and query rows past the window. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp6e3m2_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                              nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                              nk_i8_t key_exponent, nk_size_t panel_length,
                                                              nk_size_t depth, nk_f32_t scale2, nk_size_t row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++)
        scores[position_idx] = nk_attention_score_mxfp6e3m2_serial_(
            query_codes, query_scales, keys_rows + position_idx * row_bytes, key_exponent, depth, scale2);
}

/** Adds into @p output_row the panel's weights, rounded to BF16, times its cached MXFP6 E3M2
 *  value rows, @p row_bytes apart, as @c nk_attention_plane_mxfp6e3m2_serial_ decodes them at
 *  @p value_exponent, one plane entry for every row. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp6e3m2_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                  nk_byte_t const *values_rows, nk_i8_t value_exponent,
                                                                  nk_size_t panel_length, nk_size_t depth,
                                                                  nk_size_t row_bytes) {
    nk_i32_t const base = nk_attention_plane_base_serial_(value_exponent);
    float16x8_t values_f16x8[4];
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = nk_attention_bf16_weight_neon_(weights[position_idx]);
        nk_u8_t const *codes = (nk_u8_t const *)values_rows + position_idx * row_bytes, *scales = codes + depth;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e3m2x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
            nk_attention_add_block_neon_(values_f16x8,
                                         vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                         weight_f32x4, output_row + block * 32);
        }
    }
}

/** Widens @p count cached MXFP6 E3M2 rows, @p row_bytes apart, under @p base into BF16 rows of
 *  @p depth: each block decodes to F16, takes its rebased scale in F32, and narrows by truncation,
 *  exact as rebased elements carry at most four significant bits inside the plane window. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp6e3m2_neon_(nk_byte_t const *rows, nk_size_t row_bytes, nk_size_t count,
                                                            nk_size_t depth, nk_i32_t base, nk_u16_t *destination) {
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < count; row++) {
        nk_u8_t const *codes = (nk_u8_t const *)rows + row * row_bytes, *scales = codes + depth;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e3m2x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
            nk_attention_store_block_bf16_neon_(values_f16x8,
                                                vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                                destination + row * depth + block * 32);
        }
    }
}

/** Prepares the @p group_rows MXFP6E3M2 query rows of @p row_tokens and @p row_heads against a key
 *  plane at @p key_exponent: each row's codes and scales, its rebased score multiplier, whether it
 *  scores rebased, its rebased F32 row into @p rebased or, given @p query_rows, its BF16 narrowing
 *  there, its zeroed output and softmax state, and its band of keys at @p position_offset past its
 *  token. Returns whether any row scores rebased, with the keys any row sees from
 *  @p group_key_begin to @p group_key_end. */
NUMKONG_INLINE int nk_attention_group_rows_mxfp6e3m2_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads, nk_size_t group_rows,
    nk_i8_t key_exponent, nk_i32_t key_base, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_u8_t const **query_row_codes, nk_u8_t const **query_row_scales,
    nk_f32_t *rebased_scale2, int *rebased_scores, nk_f32_t (*rebased)[nk_attention_max_depth_neon_k],
    nk_u16_t (*query_rows)[nk_attention_max_depth_neon_k], nk_f32_t (*output_rows)[nk_attention_max_depth_neon_k],
    nk_f32_t *running_max2, nk_f32_t *running_sum, nk_size_t *key_begins, nk_size_t *key_ends,
    nk_size_t *group_key_begin, nk_size_t *group_key_end) {
    nk_size_t const blocks = depth / 32;
    int group_rebased = 0;
    *group_key_begin = position_count, *group_key_end = 0;
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        query_row_codes[group_row] = query_codes + token * query_stride + head_idx * depth;
        query_row_scales[group_row] = query_scales + token * query_scales_stride + head_idx * blocks;
        nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_(query_row_scales[group_row], blocks, 1,
                                                                          blocks);
        nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
        rebased_scale2[group_row] = nk_scale_f32_serial_(scale2, query_base + key_base);
        // Raw key planes, rows past the window and abnormal multipliers score exactly
        rebased_scores[group_row] = key_exponent != nk_attention_raw_plane_k &&
                                    query_exponent != nk_attention_raw_plane_k &&
                                    nk_attention_normal_f32_neon_(rebased_scale2[group_row]);
        if (rebased_scores[group_row])
            nk_attention_rebase_row_mxfp6e3m2_neon_(query_row_codes[group_row], query_row_scales[group_row], depth,
                                                    query_base, rebased[query_rows ? 0 : group_row]);
        if (rebased_scores[group_row] && query_rows)
            nk_attention_narrow_bf16_neon_(rebased[0], query_rows[group_row], depth);
        group_rebased |= rebased_scores[group_row];
        nk_attention_zero_row_neon_(output_rows[group_row], depth);
        running_max2[group_row] = NUMKONG_F32_MIN, running_sum[group_row] = 0;
        nk_diagonal_band_row_range_(band, position_offset + (nk_i64_t)token, position_count, &key_begins[group_row],
                                    &key_ends[group_row]);
        if (key_begins[group_row] >= key_ends[group_row]) continue;
        *group_key_begin = nk_min_of_two(*group_key_begin, key_begins[group_row]);
        *group_key_end = nk_max_of_two(*group_key_end, key_ends[group_row]);
    }
    return group_rebased;
}

/** Folds one widened tile of a cached MXFP6E3M2 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp6e3m2_neon_(
    nk_f32_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neon_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth), length,
                                             depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp6e3m2_neon_(query_row_codes, query_row_scales, scores,
                                                  keys_rows + offset * row_bytes, key_exponent, length, depth, scale2,
                                                  row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neon_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                             length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp6e3m2_neon_(output_row, scores, values_rows + offset * row_bytes,
                                                      value_exponent, length, depth, row_bytes);
}

/** @c nk_attention_rebase_row_mxfp4_neon_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp8e4m3_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t depth, nk_i32_t base, nk_f32_t *row) {
    float16x8_t values_f16x8[4];
    for (nk_size_t block = 0; block * 32 < depth; block++) {
        nk_attention_e4m3x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
        nk_attention_store_block_f32_neon_(
            values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)), row + block * 32);
    }
}

/** Base-2 scores of one panel of cached MXFP8 E4M3 key rows, @p row_bytes apart, through
 *  @c nk_attention_score_mxfp8e4m3_serial_, for raw key planes and query rows past the window. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp8e4m3_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                              nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                              nk_i8_t key_exponent, nk_size_t panel_length,
                                                              nk_size_t depth, nk_f32_t scale2, nk_size_t row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++)
        scores[position_idx] = nk_attention_score_mxfp8e4m3_serial_(
            query_codes, query_scales, keys_rows + position_idx * row_bytes, key_exponent, depth, scale2);
}

/** Adds into @p output_row the panel's weights, rounded to BF16, times its cached MXFP8 E4M3
 *  value rows, @p row_bytes apart, as @c nk_attention_plane_mxfp8e4m3_serial_ decodes them at
 *  @p value_exponent, one plane entry for every row. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp8e4m3_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                  nk_byte_t const *values_rows, nk_i8_t value_exponent,
                                                                  nk_size_t panel_length, nk_size_t depth,
                                                                  nk_size_t row_bytes) {
    nk_i32_t const base = nk_attention_plane_base_serial_(value_exponent);
    float16x8_t values_f16x8[4];
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = nk_attention_bf16_weight_neon_(weights[position_idx]);
        nk_u8_t const *codes = (nk_u8_t const *)values_rows + position_idx * row_bytes, *scales = codes + depth;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e4m3x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
            nk_attention_add_block_neon_(values_f16x8,
                                         vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                         weight_f32x4, output_row + block * 32);
        }
    }
}

/** Widens @p count cached MXFP8 E4M3 rows, @p row_bytes apart, under @p base into BF16 rows of
 *  @p depth: each block decodes to F16, takes its rebased scale in F32, and narrows by truncation,
 *  exact as rebased elements carry at most four significant bits inside the plane window. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp8e4m3_neon_(nk_byte_t const *rows, nk_size_t row_bytes, nk_size_t count,
                                                            nk_size_t depth, nk_i32_t base, nk_u16_t *destination) {
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < count; row++) {
        nk_u8_t const *codes = (nk_u8_t const *)rows + row * row_bytes, *scales = codes + depth;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e4m3x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
            nk_attention_store_block_bf16_neon_(values_f16x8,
                                                vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                                destination + row * depth + block * 32);
        }
    }
}

/** Prepares the @p group_rows MXFP8E4M3 query rows of @p row_tokens and @p row_heads against a key
 *  plane at @p key_exponent: each row's codes and scales, its rebased score multiplier, whether it
 *  scores rebased, its rebased F32 row into @p rebased or, given @p query_rows, its BF16 narrowing
 *  there, its zeroed output and softmax state, and its band of keys at @p position_offset past its
 *  token. Returns whether any row scores rebased, with the keys any row sees from
 *  @p group_key_begin to @p group_key_end. */
NUMKONG_INLINE int nk_attention_group_rows_mxfp8e4m3_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads, nk_size_t group_rows,
    nk_i8_t key_exponent, nk_i32_t key_base, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_u8_t const **query_row_codes, nk_u8_t const **query_row_scales,
    nk_f32_t *rebased_scale2, int *rebased_scores, nk_f32_t (*rebased)[nk_attention_max_depth_neon_k],
    nk_u16_t (*query_rows)[nk_attention_max_depth_neon_k], nk_f32_t (*output_rows)[nk_attention_max_depth_neon_k],
    nk_f32_t *running_max2, nk_f32_t *running_sum, nk_size_t *key_begins, nk_size_t *key_ends,
    nk_size_t *group_key_begin, nk_size_t *group_key_end) {
    nk_size_t const blocks = depth / 32;
    int group_rebased = 0;
    *group_key_begin = position_count, *group_key_end = 0;
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        query_row_codes[group_row] = query_codes + token * query_stride + head_idx * depth;
        query_row_scales[group_row] = query_scales + token * query_scales_stride + head_idx * blocks;
        nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_(query_row_scales[group_row], blocks, 1,
                                                                          blocks);
        nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
        rebased_scale2[group_row] = nk_scale_f32_serial_(scale2, query_base + key_base);
        // Raw key planes, rows past the window and abnormal multipliers score exactly
        rebased_scores[group_row] = key_exponent != nk_attention_raw_plane_k &&
                                    query_exponent != nk_attention_raw_plane_k &&
                                    nk_attention_normal_f32_neon_(rebased_scale2[group_row]);
        if (rebased_scores[group_row])
            nk_attention_rebase_row_mxfp8e4m3_neon_(query_row_codes[group_row], query_row_scales[group_row], depth,
                                                    query_base, rebased[query_rows ? 0 : group_row]);
        if (rebased_scores[group_row] && query_rows)
            nk_attention_narrow_bf16_neon_(rebased[0], query_rows[group_row], depth);
        group_rebased |= rebased_scores[group_row];
        nk_attention_zero_row_neon_(output_rows[group_row], depth);
        running_max2[group_row] = NUMKONG_F32_MIN, running_sum[group_row] = 0;
        nk_diagonal_band_row_range_(band, position_offset + (nk_i64_t)token, position_count, &key_begins[group_row],
                                    &key_ends[group_row]);
        if (key_begins[group_row] >= key_ends[group_row]) continue;
        *group_key_begin = nk_min_of_two(*group_key_begin, key_begins[group_row]);
        *group_key_end = nk_max_of_two(*group_key_end, key_ends[group_row]);
    }
    return group_rebased;
}

/** Folds one widened tile of a cached MXFP8E4M3 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp8e4m3_neon_(
    nk_f32_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neon_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth), length,
                                             depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp8e4m3_neon_(query_row_codes, query_row_scales, scores,
                                                  keys_rows + offset * row_bytes, key_exponent, length, depth, scale2,
                                                  row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neon_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                             length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp8e4m3_neon_(output_row, scores, values_rows + offset * row_bytes,
                                                      value_exponent, length, depth, row_bytes);
}

/** @c nk_attention_rebase_row_mxfp4_neon_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_rebase_row_mxfp8e5m2_neon_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t depth, nk_i32_t base, nk_f32_t *row) {
    float16x8_t values_f16x8[4];
    for (nk_size_t block = 0; block * 32 < depth; block++) {
        nk_attention_e5m2x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
        nk_attention_store_block_f32_neon_(
            values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)), row + block * 32);
    }
}

/** Base-2 scores of one panel of cached MXFP8 E5M2 key rows, @p row_bytes apart, through
 *  @c nk_attention_score_mxfp8e5m2_serial_, for raw key planes and query rows past the window. */
NUMKONG_INLINE void nk_attention_scores_exact_mxfp8e5m2_neon_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                              nk_f32_t *scores, nk_byte_t const *keys_rows,
                                                              nk_i8_t key_exponent, nk_size_t panel_length,
                                                              nk_size_t depth, nk_f32_t scale2, nk_size_t row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++)
        scores[position_idx] = nk_attention_score_mxfp8e5m2_serial_(
            query_codes, query_scales, keys_rows + position_idx * row_bytes, key_exponent, depth, scale2);
}

/** Adds into @p output_row the panel's weights, rounded to BF16, times its cached MXFP8 E5M2
 *  value rows, @p row_bytes apart, as @c nk_attention_plane_mxfp8e5m2_serial_ decodes them at
 *  @p value_exponent, one plane entry for every row. */
NUMKONG_INLINE void nk_attention_weighted_sum_raw_mxfp8e5m2_neon_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                  nk_byte_t const *values_rows, nk_i8_t value_exponent,
                                                                  nk_size_t panel_length, nk_size_t depth,
                                                                  nk_size_t row_bytes) {
    nk_i32_t const base = nk_attention_plane_base_serial_(value_exponent);
    float16x8_t values_f16x8[4];
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float32x4_t const weight_f32x4 = nk_attention_bf16_weight_neon_(weights[position_idx]);
        nk_u8_t const *codes = (nk_u8_t const *)values_rows + position_idx * row_bytes, *scales = codes + depth;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e5m2x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
            nk_attention_add_block_neon_(values_f16x8,
                                         vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                         weight_f32x4, output_row + block * 32);
        }
    }
}

/** Widens @p count cached MXFP8 E5M2 rows, @p row_bytes apart, under @p base into BF16 rows of
 *  @p depth: each block decodes to F16, takes its rebased scale in F32, and narrows by truncation,
 *  exact as rebased elements carry at most four significant bits inside the plane window. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp8e5m2_neon_(nk_byte_t const *rows, nk_size_t row_bytes, nk_size_t count,
                                                            nk_size_t depth, nk_i32_t base, nk_u16_t *destination) {
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < count; row++) {
        nk_u8_t const *codes = (nk_u8_t const *)rows + row * row_bytes, *scales = codes + depth;
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_attention_e5m2x32_to_f16x8x4_neon_(codes + block * 32, values_f16x8);
            nk_attention_store_block_bf16_neon_(values_f16x8,
                                                vdupq_n_f32(nk_attention_rebased_scale_serial_(scales[block], base)),
                                                destination + row * depth + block * 32);
        }
    }
}

/** Prepares the @p group_rows MXFP8E5M2 query rows of @p row_tokens and @p row_heads against a key
 *  plane at @p key_exponent: each row's codes and scales, its rebased score multiplier, whether it
 *  scores rebased, its rebased F32 row into @p rebased or, given @p query_rows, its BF16 narrowing
 *  there, its zeroed output and softmax state, and its band of keys at @p position_offset past its
 *  token. Returns whether any row scores rebased, with the keys any row sees from
 *  @p group_key_begin to @p group_key_end. */
NUMKONG_INLINE int nk_attention_group_rows_mxfp8e5m2_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads, nk_size_t group_rows,
    nk_i8_t key_exponent, nk_i32_t key_base, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_u8_t const **query_row_codes, nk_u8_t const **query_row_scales,
    nk_f32_t *rebased_scale2, int *rebased_scores, nk_f32_t (*rebased)[nk_attention_max_depth_neon_k],
    nk_u16_t (*query_rows)[nk_attention_max_depth_neon_k], nk_f32_t (*output_rows)[nk_attention_max_depth_neon_k],
    nk_f32_t *running_max2, nk_f32_t *running_sum, nk_size_t *key_begins, nk_size_t *key_ends,
    nk_size_t *group_key_begin, nk_size_t *group_key_end) {
    nk_size_t const blocks = depth / 32;
    int group_rebased = 0;
    *group_key_begin = position_count, *group_key_end = 0;
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        query_row_codes[group_row] = query_codes + token * query_stride + head_idx * depth;
        query_row_scales[group_row] = query_scales + token * query_scales_stride + head_idx * blocks;
        nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_(query_row_scales[group_row], blocks, 1,
                                                                          blocks);
        nk_i32_t const query_base = nk_attention_plane_base_serial_(query_exponent);
        rebased_scale2[group_row] = nk_scale_f32_serial_(scale2, query_base + key_base);
        // Raw key planes, rows past the window and abnormal multipliers score exactly
        rebased_scores[group_row] = key_exponent != nk_attention_raw_plane_k &&
                                    query_exponent != nk_attention_raw_plane_k &&
                                    nk_attention_normal_f32_neon_(rebased_scale2[group_row]);
        if (rebased_scores[group_row])
            nk_attention_rebase_row_mxfp8e5m2_neon_(query_row_codes[group_row], query_row_scales[group_row], depth,
                                                    query_base, rebased[query_rows ? 0 : group_row]);
        if (rebased_scores[group_row] && query_rows)
            nk_attention_narrow_bf16_neon_(rebased[0], query_rows[group_row], depth);
        group_rebased |= rebased_scores[group_row];
        nk_attention_zero_row_neon_(output_rows[group_row], depth);
        running_max2[group_row] = NUMKONG_F32_MIN, running_sum[group_row] = 0;
        nk_diagonal_band_row_range_(band, position_offset + (nk_i64_t)token, position_count, &key_begins[group_row],
                                    &key_ends[group_row]);
        if (key_begins[group_row] >= key_ends[group_row]) continue;
        *group_key_begin = nk_min_of_two(*group_key_begin, key_begins[group_row]);
        *group_key_end = nk_max_of_two(*group_key_end, key_ends[group_row]);
    }
    return group_rebased;
}

/** Folds one widened tile of a cached MXFP8E5M2 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp8e5m2_neon_(
    nk_f32_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neon_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth), length,
                                             depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp8e5m2_neon_(query_row_codes, query_row_scales, scores,
                                                  keys_rows + offset * row_bytes, key_exponent, length, depth, scale2,
                                                  row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neon_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                             length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp8e5m2_neon_(output_row, scores, values_rows + offset * row_bytes,
                                                      value_exponent, length, depth, row_bytes);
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

/** Widens keys @p key_begin up to @p key_end into F32 rows as wide as the pack's. */
NUMKONG_INLINE void nk_attention_unpack_bf16_neon_(nk_byte_t const *keys_head, nk_byte_t const *values_head,
                                                   nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                   nk_f32_t *keys, nk_f32_t *values) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    for (nk_size_t position_index = key_begin; position_index < key_end; position_index++) {
        nk_bf16_t const *key_row = (nk_bf16_t const *)keys_head + position_index * depth_padded;
        nk_bf16_t const *value_row = (nk_bf16_t const *)values_head + position_index * depth_padded;
        nk_size_t const first_value = (position_index - key_begin) * depth_padded;
        for (nk_size_t channel_index = 0; channel_index < depth_padded; channel_index += 4) {
            vst1q_f32(keys + first_value + channel_index, nk_load_bf16x4_as_f32_neon_(key_row + channel_index));
            vst1q_f32(values + first_value + channel_index, nk_load_bf16x4_as_f32_neon_(value_row + channel_index));
        }
    }
}

/** Zeroes @p count floats of a gradient row, the tail through a partial store. */
NUMKONG_INLINE void nk_attention_backward_zero_row_neon_(nk_f32_t *row, nk_size_t count) {
    for (nk_size_t channel = 0; channel < count; channel += 4)
        nk_dots_store_b32x4_neon_((nk_u32_t *)row + channel, vdupq_n_u32(0), count - channel);
}

/** SIMD twin of @c nk_attention_backward_begin_serial_: zeroes the gradient rows of
 *  task @p task_index. */
NUMKONG_INLINE void nk_attention_backward_zero_neon_(void const *key_value_packed, nk_f32_t *query_gradient,
                                                     nk_f32_t *key_gradient, nk_f32_t *value_gradient,
                                                     nk_size_t head_count, nk_size_t depth,
                                                     nk_u32_t const *query_offsets, nk_size_t query_gradient_stride,
                                                     nk_size_t key_value_gradient_stride, nk_size_t task_index) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth;
    for (nk_size_t position_index = 0; position_index < key_lengths[segment_index]; position_index++) {
        nk_attention_backward_zero_row_neon_(key_gradient + first_gradient + position_index * gradient_stride_floats,
                                             depth);
        nk_attention_backward_zero_row_neon_(value_gradient + first_gradient + position_index * gradient_stride_floats,
                                             depth);
    }
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    for (nk_size_t token = query_offsets[segment_index]; token < query_offsets[segment_index + 1]; token++)
        nk_attention_backward_zero_row_neon_(
            query_gradient + token * query_gradient_stride_floats + key_value_head_index * head_group_size * depth,
            head_group_size * depth);
}

/** F32 scratch values of one backward block at @p depth channels padded to 8: Qᵀ, dOᵀ, Q and dO
 *  rows, the weights of one key tile, the score gradients of a panel and six per-row values. */
NUMKONG_INLINE nk_size_t nk_attention_backward_scratch_f32_neon_(nk_size_t depth) {
    return (4 * nk_size_round_up_to_multiple_(depth, 8) + nk_attention_backward_keys_neon_k +
            nk_attention_panel_neon_k + 6) *
           nk_attention_backward_rows_neon_k;
}

/** A panel of F32 key and value rows and the block scratch, which block-scaled packs decode into
 *  at every depth. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_f32_neon_(nk_size_t depth) {
    return (2 * nk_attention_panel_neon_k * nk_size_round_up_to_multiple_(depth, 8) +
            nk_attention_backward_scratch_f32_neon_(depth)) *
           sizeof(nk_f32_t);
}

/** @c nk_attention_backward_bytes_f32_neon_ below the depth limit; past it the pack holds the F32
 *  rows, so the block scratch alone. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_bf16_neon_(nk_size_t depth) {
    return depth > nk_attention_max_depth_neon_k ? nk_attention_backward_scratch_f32_neon_(depth) * sizeof(nk_f32_t)
                                                 : nk_attention_backward_bytes_f32_neon_(depth);
}

/** Adds one channel of Sᵀ and dPᵀ for eight block rows: the key and value channels of four keys,
 *  broadcast in @p keys_f32x4 and @p values_f32x4, times that channel's rows of Qᵀ and dOᵀ. */
NUMKONG_INLINE void nk_attention_backward_channel_f32x4x2_neon_(nk_f32_t const *queries, nk_f32_t const *gradients,
                                                                float32x4_t const keys_f32x4[4],
                                                                float32x4_t const values_f32x4[4],
                                                                float32x4_t scores_f32x4[4][2],
                                                                float32x4_t products_f32x4[4][2]) {
    float32x4_t const query0_f32x4 = vld1q_f32(queries), query1_f32x4 = vld1q_f32(queries + 4);
    float32x4_t const gradient0_f32x4 = vld1q_f32(gradients), gradient1_f32x4 = vld1q_f32(gradients + 4);
    for (nk_size_t key = 0; key < 4; key++) {
        scores_f32x4[key][0] = vfmaq_f32(scores_f32x4[key][0], keys_f32x4[key], query0_f32x4);
        scores_f32x4[key][1] = vfmaq_f32(scores_f32x4[key][1], keys_f32x4[key], query1_f32x4);
        products_f32x4[key][0] = vfmaq_f32(products_f32x4[key][0], values_f32x4[key], gradient0_f32x4);
        products_f32x4[key][1] = vfmaq_f32(products_f32x4[key][1], values_f32x4[key], gradient1_f32x4);
    }
}

/** Adds one block row to dV and dK of four keys over eight channels: the row's weights and score
 *  gradients, broadcast in @p weights_f32x4 and @p score_gradients_f32x4, times its dO and Q. */
NUMKONG_INLINE void nk_attention_backward_row_f32x4x2_neon_(nk_f32_t const *gradient_row, nk_f32_t const *query_row,
                                                            float32x4_t const weights_f32x4[4],
                                                            float32x4_t const score_gradients_f32x4[4],
                                                            float32x4_t value_gradients_f32x4[4][2],
                                                            float32x4_t key_gradients_f32x4[4][2]) {
    float32x4_t const gradient0_f32x4 = vld1q_f32(gradient_row), gradient1_f32x4 = vld1q_f32(gradient_row + 4);
    float32x4_t const query0_f32x4 = vld1q_f32(query_row), query1_f32x4 = vld1q_f32(query_row + 4);
    for (nk_size_t key = 0; key < 4; key++) {
        value_gradients_f32x4[key][0] = vfmaq_f32(value_gradients_f32x4[key][0], weights_f32x4[key], gradient0_f32x4);
        value_gradients_f32x4[key][1] = vfmaq_f32(value_gradients_f32x4[key][1], weights_f32x4[key], gradient1_f32x4);
        key_gradients_f32x4[key][0] = vfmaq_f32(key_gradients_f32x4[key][0], score_gradients_f32x4[key], query0_f32x4);
        key_gradients_f32x4[key][1] = vfmaq_f32(key_gradients_f32x4[key][1], score_gradients_f32x4[key], query1_f32x4);
    }
}

/** Weights P and score gradients dS of the key at @p position for the four block rows whose values
 *  start at @p log_sum_exp2, @p row_dots and the band bounds, from their Sᵀ and dPᵀ lanes and
 *  their score multipliers @p scale2_f32x4. Rows outside whose band the key falls weigh zero,
 *  whatever their scores. */
NUMKONG_INLINE void nk_attention_backward_weights_f32x4_neon_(float32x4_t scores_f32x4, float32x4_t products_f32x4,
                                                              nk_size_t position, nk_f32_t const *log_sum_exp2,
                                                              nk_f32_t const *row_dots, nk_i32_t const *visible_begin,
                                                              nk_i32_t const *visible_end, nk_f32_t scale,
                                                              float32x4_t scale2_f32x4, float32x4_t *weight_f32x4,
                                                              float32x4_t *score_gradient_f32x4) {
    int32x4_t const position_i32x4 = vdupq_n_s32((nk_i32_t)position);
    uint32x4_t const visible_u32x4 = vandq_u32(vcleq_s32(vld1q_s32(visible_begin), position_i32x4),
                                               vcltq_s32(position_i32x4, vld1q_s32(visible_end)));
    float32x4_t const exponent_f32x4 = vnegq_f32(vfmsq_f32(vld1q_f32(log_sum_exp2), scores_f32x4, scale2_f32x4));
    float32x4_t const weight_masked_f32x4 = vreinterpretq_f32_u32(
        vandq_u32(visible_u32x4, vreinterpretq_u32_f32(nk_exp2_f32x4_neon_(exponent_f32x4))));
    float32x4_t const gradient_f32x4 = vmulq_f32(
        vmulq_f32(weight_masked_f32x4, vsubq_f32(products_f32x4, vld1q_f32(row_dots))), vdupq_n_f32(scale));
    *weight_f32x4 = weight_masked_f32x4;
    *score_gradient_f32x4 = vreinterpretq_f32_u32(vandq_u32(visible_u32x4, vreinterpretq_u32_f32(gradient_f32x4)));
}

/** Mantissas in [1, 2) of the lanes of @p values_f32x4, signs kept, and their powers of two in
 *  @p exponents_i32x4, subnormals included, as @c nk_split_f32_serial_ splits one value; zero and
 *  non-finite lanes are the caller's to mask. */
NUMKONG_INLINE float32x4_t nk_attention_backward_split_f32x4_neon_(float32x4_t values_f32x4,
                                                                   int32x4_t *exponents_i32x4) {
    uint32x4_t const bits_u32x4 = vreinterpretq_u32_f32(values_f32x4);
    uint32x4_t const subnormal_u32x4 = vceqzq_u32(vandq_u32(bits_u32x4, vdupq_n_u32(0x7F800000u)));
    uint32x4_t const wide_u32x4 = vbslq_u32(subnormal_u32x4,
                                            vreinterpretq_u32_f32(vmulq_n_f32(values_f32x4, 16777216.0f)), bits_u32x4);
    int32x4_t const biased_i32x4 = vreinterpretq_s32_u32(vandq_u32(vshrq_n_u32(wide_u32x4, 23), vdupq_n_u32(0xFF)));
    *exponents_i32x4 = vsubq_s32(vsubq_s32(biased_i32x4, vdupq_n_s32(127)),
                                 vandq_s32(vreinterpretq_s32_u32(subnormal_u32x4), vdupq_n_s32(24)));
    return vreinterpretq_f32_u32(vorrq_u32(vandq_u32(wide_u32x4, vdupq_n_u32(0x807FFFFFu)), vdupq_n_u32(0x3F800000u)));
}

/** 2 to each lane of @p exponents_i32x4, none above 127: normal down to 2⁻¹²⁶, subnormal down to
 *  2⁻¹⁴⁹, and zero below. */
NUMKONG_INLINE float32x4_t nk_attention_backward_power_i32x4_neon_(int32x4_t exponents_i32x4) {
    uint32x4_t const normal_u32x4 = vreinterpretq_u32_s32(
        vshlq_n_s32(vaddq_s32(exponents_i32x4, vdupq_n_s32(127)), 23));
    uint32x4_t const subnormal_u32x4 = vshlq_u32(vdupq_n_u32(1), vaddq_s32(exponents_i32x4, vdupq_n_s32(149)));
    uint32x4_t const is_normal_u32x4 = vcgeq_s32(exponents_i32x4, vdupq_n_s32(-126));
    uint32x4_t const is_subnormal_u32x4 = vcgeq_s32(exponents_i32x4, vdupq_n_s32(-149));
    return vreinterpretq_f32_u32(
        vbslq_u32(is_normal_u32x4, normal_u32x4, vandq_u32(is_subnormal_u32x4, subnormal_u32x4)));
}

/** dS of four rows against one key whose lanes in @p score_gradient_f32x4 overflowed through dP or
 *  D from finite dO, V and O: dO · (V − O) again, each term a mantissa product under the largest
 *  term's power of two, which @c nk_attention_backward_recentered_serial_ restores with P and the
 *  scale. V takes @p value_high and @p value_low as dPᵀ does and halves with O, so V − O never
 *  overflows; lanes that meet a non-finite operand keep their IEEE result. */
NUMKONG_INLINE float32x4_t nk_attention_backward_recenter_f32x4_neon_(
    float32x4_t score_gradient_f32x4, float32x4_t weight_f32x4, nk_f32_t const *gradient_rows, nk_size_t depth_padded,
    nk_f32_t const *value_row, nk_f32_t const *const *output_rows, nk_size_t depth, nk_f32_t scale, nk_f32_t value_high,
    nk_f32_t value_low) {
    if (vminvq_u32(vcaltq_f32(score_gradient_f32x4, vdupq_n_f32(NUMKONG_F32_INF)))) return score_gradient_f32x4;
    float32x4_t const infinity_f32x4 = vdupq_n_f32(NUMKONG_F32_INF);
    int32x4_t const none_i32x4 = vdupq_n_s32(-(1 << 30));
    nk_f32_t gradients[4], weights[4];
    vst1q_f32(gradients, score_gradient_f32x4), vst1q_f32(weights, weight_f32x4);
    for (nk_size_t lane = 0; lane < 4; lane++) {
        if (!output_rows[lane] || nk_f32_is_finite_serial_(gradients[lane])) continue;
        nk_f32_t const *gradient_row = gradient_rows + lane * depth_padded;
        uint32x4_t finite_u32x4 = vdupq_n_u32(~0u);
        int32x4_t largest_i32x4 = none_i32x4;
        // The first pass finds the largest term and the operands' finiteness, and discards its sum
        for (int pass = 0; pass < 2; pass++) {
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = vmaxvq_s32(largest_i32x4) - FLT_MAX_EXP / 2;
            float32x4_t sum_f32x4 = vdupq_n_f32(0), compensation_f32x4 = vdupq_n_f32(0);
            for (nk_size_t channel = 0; channel < depth; channel += 4) {
                nk_size_t const count = depth - channel;
                float32x4_t const value_f32x4 = vreinterpretq_f32_u32(
                    nk_dots_load_b32x4_neon_((nk_u32_t const *)value_row + channel, count));
                float32x4_t const output_f32x4 = vreinterpretq_f32_u32(
                    nk_dots_load_b32x4_neon_((nk_u32_t const *)output_rows[lane] + channel, count));
                float32x4_t const gradient_f32x4 = vld1q_f32(gradient_row + channel);
                float32x4_t const difference_f32x4 = vsubq_f32(
                    vmulq_n_f32(vmulq_n_f32(vmulq_n_f32(value_f32x4, 0.5f), value_high), value_low),
                    vmulq_n_f32(output_f32x4, 0.5f));
                int32x4_t gradient_exponents_i32x4, difference_exponents_i32x4;
                float32x4_t const gradient_mantissas_f32x4 = nk_attention_backward_split_f32x4_neon_(
                    gradient_f32x4, &gradient_exponents_i32x4);
                float32x4_t const difference_mantissas_f32x4 = nk_attention_backward_split_f32x4_neon_(
                    difference_f32x4, &difference_exponents_i32x4);
                int32x4_t const terms_i32x4 = vaddq_s32(vaddq_s32(gradient_exponents_i32x4, difference_exponents_i32x4),
                                                        vdupq_n_s32(1));
                uint32x4_t const nonzero_u32x4 = vbicq_u32(vmvnq_u32(vceqzq_f32(gradient_f32x4)),
                                                           vceqzq_f32(difference_f32x4));
                finite_u32x4 = vandq_u32(finite_u32x4, vandq_u32(vcaltq_f32(gradient_f32x4, infinity_f32x4),
                                                                 vcaltq_f32(difference_f32x4, infinity_f32x4)));
                largest_i32x4 = vmaxq_s32(largest_i32x4, vbslq_s32(nonzero_u32x4, terms_i32x4, none_i32x4));
                float32x4_t const terms_f32x4 = vmulq_f32(
                    vmulq_f32(gradient_mantissas_f32x4, difference_mantissas_f32x4),
                    nk_attention_backward_power_i32x4_neon_(vsubq_s32(terms_i32x4, vdupq_n_s32(base))));
                float32x4_t const term_f32x4 = vreinterpretq_f32_u32(
                    vandq_u32(nonzero_u32x4, vreinterpretq_u32_f32(terms_f32x4)));
                float32x4_t const running_f32x4 = vaddq_f32(sum_f32x4, term_f32x4);
                float32x4_t const recovered_f32x4 = vsubq_f32(running_f32x4, sum_f32x4);
                compensation_f32x4 = vaddq_f32(
                    compensation_f32x4, vaddq_f32(vsubq_f32(sum_f32x4, vsubq_f32(running_f32x4, recovered_f32x4)),
                                                  vsubq_f32(term_f32x4, recovered_f32x4)));
                sum_f32x4 = running_f32x4;
            }
            if (!vminvq_u32(finite_u32x4)) break;
            if (!pass) continue;
            nk_f32_t sums[4], compensations[4];
            vst1q_f32(sums, sum_f32x4), vst1q_f32(compensations, compensation_f32x4);
            gradients[lane] = nk_attention_backward_recentered_serial_(
                gradients[lane], nk_attention_backward_compensated_serial_(sums, compensations, 4), base, weights[lane],
                scale);
        }
    }
    return vld1q_f32(gradients);
}

/** Whether every one of @p count F32 values at @p values is finite. */
NUMKONG_INLINE int nk_attention_backward_finite_f32_neon_(nk_f32_t const *values, nk_size_t count) {
    uint32x4_t finite_u32x4 = vdupq_n_u32(~0u);
    for (nk_size_t index = 0; index < count; index += 4)
        finite_u32x4 = vandq_u32(
            finite_u32x4,
            vcaltq_f32(vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_((nk_u32_t const *)values + index, count - index)),
                       vdupq_n_f32(NUMKONG_F32_INF)));
    return vminvq_u32(finite_u32x4) != 0;
}

/** dV and dK of a key tile's four keys over a block's rows from the weights P and the score
 *  gradients dS @c nk_attention_backward_tile_f32x4x4_neon_ left, with dS taking each row's query
 *  base as @p query_high times @p query_low. Unless @p finite_rows, a row adds only to the keys it
 *  sees wherever some row misses a key. */
NUMKONG_INLINE void nk_attention_backward_tile_gradients_f32x4x4_neon_(
    nk_size_t tile_first, nk_size_t tile_live, nk_size_t key_first, nk_size_t depth, nk_size_t live_rows,
    nk_f32_t const *query_rows, nk_f32_t const *gradient_rows, nk_i32_t const *visible_begin,
    nk_i32_t const *visible_end, nk_f32_t const *query_high, nk_f32_t const *query_low, nk_f32_t const *weights,
    nk_f32_t const *score_gradients, nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows,
    nk_size_t gradient_stride_floats, int finite_rows) {
    nk_size_t const rows = nk_attention_backward_rows_neon_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    // Dead keys read their own dS strips, so no path reads memory this call did not write
    nk_f32_t const *gradient_strips[4];
    for (nk_size_t key = 0; key < 4; key++)
        gradient_strips[key] = key < tile_live ? score_gradients + (tile_first - key_first + key) * rows
                                               : weights + key * rows;
    // dS times a query base can overflow or fall below normal where dS · Q does not, so such tiles
    // take Q first
    nk_f32_t const smallest_normal = nk_f32_power_of_two_serial_(1 - nk_f32_exponent_serial_(NUMKONG_F32_MIN));
    int scaled_out_of_range = 0;
    for (nk_size_t row = 0; row < live_rows; row++)
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_f32_t const raw = gradient_strips[key][row], scaled = raw * query_high[row] * query_low[row];
            nk_f32_t const scaled_magnitude = scaled < 0 ? -scaled : scaled;
            scaled_out_of_range |= (nk_f32_is_finite_serial_(raw) && !nk_f32_is_finite_serial_(scaled)) ||
                                   (raw != 0 && scaled_magnitude < smallest_normal);
        }
    // Zero weights of unseen keys times an infinite or NaN Q or dO would still be NaN
    int const masked = scaled_out_of_range ||
                       (!finite_rows && !nk_attention_backward_covered_serial_(visible_begin, visible_end, live_rows,
                                                                               tile_first, tile_first + tile_live));
    for (nk_size_t channel = 0; channel < depth_padded; channel += 8) {
        nk_size_t const low_count = depth - channel, high_count = depth > channel + 4 ? depth - channel - 4 : 0;
        float32x4_t value_gradients_f32x4[4][2], key_gradients_f32x4[4][2];
        for (nk_size_t key = 0; key < 4; key++) {
            // A dead key reads nothing through zero counts at the last live key's rows
            nk_size_t const live_key = key < tile_live ? key : tile_live - 1;
            nk_u32_t const *value_row = (nk_u32_t const *)value_gradient_rows +
                                        (tile_first + live_key) * gradient_stride_floats + channel;
            nk_u32_t const *key_row = (nk_u32_t const *)key_gradient_rows +
                                      (tile_first + live_key) * gradient_stride_floats + channel;
            nk_size_t const live_low = key < tile_live ? low_count : 0, live_high = key < tile_live ? high_count : 0;
            // An empty high half reads at the row's start, as a pointer past the row is not formed
            nk_size_t const high_offset = live_high ? 4 : 0;
            value_gradients_f32x4[key][0] = vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_(value_row, live_low));
            value_gradients_f32x4[key][1] = vreinterpretq_f32_u32(
                nk_dots_load_b32x4_neon_(value_row + high_offset, live_high));
            key_gradients_f32x4[key][0] = vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_(key_row, live_low));
            key_gradients_f32x4[key][1] = vreinterpretq_f32_u32(
                nk_dots_load_b32x4_neon_(key_row + high_offset, live_high));
        }
        for (nk_size_t row = 0; masked && row < live_rows; row++) {
            float32x4_t const gradient0_f32x4 = vld1q_f32(gradient_rows + row * depth_padded + channel);
            float32x4_t const gradient1_f32x4 = vld1q_f32(gradient_rows + row * depth_padded + channel + 4);
            float32x4_t const query0_f32x4 = vld1q_f32(query_rows + row * depth_padded + channel);
            float32x4_t const query1_f32x4 = vld1q_f32(query_rows + row * depth_padded + channel + 4);
            for (nk_size_t key = 0; key < tile_live; key++) {
                nk_i32_t const position = (nk_i32_t)(tile_first + key);
                if (position < visible_begin[row] || position >= visible_end[row]) continue;
                nk_f32_t const weight = weights[key * rows + row], gradient = gradient_strips[key][row];
                value_gradients_f32x4[key][0] = vfmaq_n_f32(value_gradients_f32x4[key][0], gradient0_f32x4, weight);
                value_gradients_f32x4[key][1] = vfmaq_n_f32(value_gradients_f32x4[key][1], gradient1_f32x4, weight);
                key_gradients_f32x4[key][0] = vfmaq_n_f32(
                    key_gradients_f32x4[key][0], vmulq_n_f32(vmulq_n_f32(query0_f32x4, gradient), query_high[row]),
                    query_low[row]);
                key_gradients_f32x4[key][1] = vfmaq_n_f32(
                    key_gradients_f32x4[key][1], vmulq_n_f32(vmulq_n_f32(query1_f32x4, gradient), query_high[row]),
                    query_low[row]);
            }
        }
        // Rows past the live ones hold zeros, so whole quads of rows add nothing from them
        for (nk_size_t row = 0; !masked && row < live_rows; row += 4) {
            float32x4_t weights_f32x4[4], score_gradients_f32x4[4], lane_weights_f32x4[4], lane_gradients_f32x4[4];
            float32x4_t const query_high_f32x4 = vld1q_f32(query_high + row),
                              query_low_f32x4 = vld1q_f32(query_low + row);
            for (nk_size_t key = 0; key < 4; key++)
                weights_f32x4[key] = vld1q_f32(weights + key * rows + row),
                score_gradients_f32x4[key] = vmulq_f32(
                    vmulq_f32(vld1q_f32(gradient_strips[key] + row), query_high_f32x4), query_low_f32x4);
            nk_f32_t const *gradient_row = gradient_rows + row * depth_padded + channel;
            nk_f32_t const *query_row = query_rows + row * depth_padded + channel;
            for (nk_size_t key = 0; key < 4; key++)
                lane_weights_f32x4[key] = vdupq_laneq_f32(weights_f32x4[key], 0),
                lane_gradients_f32x4[key] = vdupq_laneq_f32(score_gradients_f32x4[key], 0);
            nk_attention_backward_row_f32x4x2_neon_(gradient_row, query_row, lane_weights_f32x4, lane_gradients_f32x4,
                                                    value_gradients_f32x4, key_gradients_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_weights_f32x4[key] = vdupq_laneq_f32(weights_f32x4[key], 1),
                lane_gradients_f32x4[key] = vdupq_laneq_f32(score_gradients_f32x4[key], 1);
            nk_attention_backward_row_f32x4x2_neon_(gradient_row + depth_padded, query_row + depth_padded,
                                                    lane_weights_f32x4, lane_gradients_f32x4, value_gradients_f32x4,
                                                    key_gradients_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_weights_f32x4[key] = vdupq_laneq_f32(weights_f32x4[key], 2),
                lane_gradients_f32x4[key] = vdupq_laneq_f32(score_gradients_f32x4[key], 2);
            nk_attention_backward_row_f32x4x2_neon_(gradient_row + 2 * depth_padded, query_row + 2 * depth_padded,
                                                    lane_weights_f32x4, lane_gradients_f32x4, value_gradients_f32x4,
                                                    key_gradients_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_weights_f32x4[key] = vdupq_laneq_f32(weights_f32x4[key], 3),
                lane_gradients_f32x4[key] = vdupq_laneq_f32(score_gradients_f32x4[key], 3);
            nk_attention_backward_row_f32x4x2_neon_(gradient_row + 3 * depth_padded, query_row + 3 * depth_padded,
                                                    lane_weights_f32x4, lane_gradients_f32x4, value_gradients_f32x4,
                                                    key_gradients_f32x4);
        }
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_u32_t *value_row = (nk_u32_t *)value_gradient_rows + (tile_first + key) * gradient_stride_floats +
                                  channel;
            nk_u32_t *key_row = (nk_u32_t *)key_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            nk_dots_store_b32x4_neon_(value_row, vreinterpretq_u32_f32(value_gradients_f32x4[key][0]), low_count);
            nk_dots_store_b32x4_neon_(key_row, vreinterpretq_u32_f32(key_gradients_f32x4[key][0]), low_count);
            if (!high_count) continue;
            nk_dots_store_b32x4_neon_(value_row + 4, vreinterpretq_u32_f32(value_gradients_f32x4[key][1]), high_count);
            nk_dots_store_b32x4_neon_(key_row + 4, vreinterpretq_u32_f32(key_gradients_f32x4[key][1]), high_count);
        }
    }
}

/** One key tile of a backward block: Sᵀ and dPᵀ for four keys against the block's 16 rows, eight at
 *  a time, their weights P and score gradients dS, then dV and dK of those keys over the rows. Keys
 *  past @p tile_live repeat the last live row; they are invisible to every row and never stored.
 *  Scores take each row's shift beside @p row_scale2 twice, then its @p row_scale2, and dPᵀ the
 *  power @p product_high times @p product_low. Q rows stay under their bases, which dS takes for dK
 *  as @p query_high times @p query_low;
 *  @p output_rows serve @c nk_attention_backward_recenter_f32x4_neon_. Unless @p finite_rows, a row
 *  adds only to the keys it sees wherever some row misses a key. */
NUMKONG_INLINE void nk_attention_backward_tile_f32x4x4_neon_(
    nk_f32_t const *keys, nk_f32_t const *values, nk_size_t row_values, nk_size_t tile_first, nk_size_t tile_live,
    nk_size_t key_first, nk_size_t depth, nk_size_t live_rows, nk_f32_t const *queries_transposed,
    nk_f32_t const *gradients_transposed, nk_f32_t const *query_rows, nk_f32_t const *gradient_rows,
    nk_f32_t const *log_sum_exp2, nk_f32_t const *row_dots, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    nk_f32_t scale, nk_f32_t const *row_scale2, nk_f32_t product_high, nk_f32_t product_low, nk_f32_t const *query_high,
    nk_f32_t const *query_low, nk_f32_t const *const *output_rows, nk_f32_t *weights, nk_f32_t *score_gradients,
    nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows, nk_size_t gradient_stride_floats, int finite_rows) {
    nk_size_t const rows = nk_attention_backward_rows_neon_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_f32_t const *key_rows[4], *value_rows[4];
    for (nk_size_t key = 0; key < 4; key++) {
        nk_size_t const offset = (tile_first - key_first + (key < tile_live ? key : tile_live - 1)) * row_values;
        key_rows[key] = keys + offset, value_rows[key] = values + offset;
    }
    for (nk_size_t half = 0; half < rows; half += 8) {
        float32x4_t scores_f32x4[4][2], products_f32x4[4][2], lane_keys_f32x4[4], lane_values_f32x4[4];
        for (nk_size_t key = 0; key < 4; key++)
            for (nk_size_t part = 0; part < 2; part++)
                scores_f32x4[key][part] = vdupq_n_f32(0), products_f32x4[key][part] = vdupq_n_f32(0);
        nk_f32_t const *queries = queries_transposed + half, *gradients = gradients_transposed + half;
        nk_size_t channel = 0;
        // Pack rows past the depth limit end there, so the last channels broadcast one at a time
        for (; channel + 4 <= depth; channel += 4) {
            float32x4_t keys_f32x4[4], values_f32x4[4];
            for (nk_size_t key = 0; key < 4; key++)
                keys_f32x4[key] = vld1q_f32(key_rows[key] + channel),
                values_f32x4[key] = vld1q_f32(value_rows[key] + channel);
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_f32x4[key] = vdupq_laneq_f32(keys_f32x4[key], 0),
                lane_values_f32x4[key] = vdupq_laneq_f32(values_f32x4[key], 0);
            nk_attention_backward_channel_f32x4x2_neon_(queries + channel * rows, gradients + channel * rows,
                                                        lane_keys_f32x4, lane_values_f32x4, scores_f32x4,
                                                        products_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_f32x4[key] = vdupq_laneq_f32(keys_f32x4[key], 1),
                lane_values_f32x4[key] = vdupq_laneq_f32(values_f32x4[key], 1);
            nk_attention_backward_channel_f32x4x2_neon_(queries + (channel + 1) * rows,
                                                        gradients + (channel + 1) * rows, lane_keys_f32x4,
                                                        lane_values_f32x4, scores_f32x4, products_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_f32x4[key] = vdupq_laneq_f32(keys_f32x4[key], 2),
                lane_values_f32x4[key] = vdupq_laneq_f32(values_f32x4[key], 2);
            nk_attention_backward_channel_f32x4x2_neon_(queries + (channel + 2) * rows,
                                                        gradients + (channel + 2) * rows, lane_keys_f32x4,
                                                        lane_values_f32x4, scores_f32x4, products_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_f32x4[key] = vdupq_laneq_f32(keys_f32x4[key], 3),
                lane_values_f32x4[key] = vdupq_laneq_f32(values_f32x4[key], 3);
            nk_attention_backward_channel_f32x4x2_neon_(queries + (channel + 3) * rows,
                                                        gradients + (channel + 3) * rows, lane_keys_f32x4,
                                                        lane_values_f32x4, scores_f32x4, products_f32x4);
        }
        for (; channel < depth; channel++) {
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_f32x4[key] = vld1q_dup_f32(key_rows[key] + channel),
                lane_values_f32x4[key] = vld1q_dup_f32(value_rows[key] + channel);
            nk_attention_backward_channel_f32x4x2_neon_(queries + channel * rows, gradients + channel * rows,
                                                        lane_keys_f32x4, lane_values_f32x4, scores_f32x4,
                                                        products_f32x4);
        }
        // The value plane's power applies to dPᵀ as serial's does, in two exact steps
        for (nk_size_t key = 0; key < 4; key++)
            for (nk_size_t part = 0; part < 2; part++) {
                float32x4_t const shift_f32x4 = vld1q_f32(row_scale2 + rows + half + part * 4);
                products_f32x4[key][part] = vmulq_n_f32(vmulq_n_f32(products_f32x4[key][part], product_high),
                                                        product_low),
                scores_f32x4[key][part] = vmulq_f32(vmulq_f32(scores_f32x4[key][part], shift_f32x4), shift_f32x4);
            }
        for (nk_size_t key = 0; key < 4; key++) {
            // A dead key's dS lands on its own weights, which nothing past this tile reads
            nk_f32_t *key_score_gradients = key < tile_live ? score_gradients + (tile_first - key_first + key) * rows
                                                            : weights + key * rows;
            for (nk_size_t part = 0; part < 2; part++) {
                nk_size_t const row = half + part * 4;
                float32x4_t weight_f32x4, score_gradient_f32x4;
                nk_attention_backward_weights_f32x4_neon_(
                    scores_f32x4[key][part], products_f32x4[key][part], tile_first + key, log_sum_exp2 + row,
                    row_dots + row, visible_begin + row, visible_end + row, scale, vld1q_f32(row_scale2 + row),
                    &weight_f32x4, &score_gradient_f32x4);
                score_gradient_f32x4 = nk_attention_backward_recenter_f32x4_neon_(
                    score_gradient_f32x4, weight_f32x4, gradient_rows + row * depth_padded, depth_padded,
                    value_rows[key], output_rows + row, depth, scale, product_high, product_low);
                vst1q_f32(weights + key * rows + row, weight_f32x4);
                vst1q_f32(key_score_gradients + row, score_gradient_f32x4);
            }
        }
    }
    nk_attention_backward_tile_gradients_f32x4x4_neon_(tile_first, tile_live, key_first, depth, live_rows, query_rows,
                                                       gradient_rows, visible_begin, visible_end, query_high, query_low,
                                                       weights, score_gradients, key_gradient_rows, value_gradient_rows,
                                                       gradient_stride_floats, finite_rows);
}

/** Adds the key at @p position, its F32 channels in @p keys_f32x4, times the score gradients
 *  @p gradients of four rows into the dQ accumulators of those of the rows that see it. */
NUMKONG_INLINE void nk_attention_backward_queries_masked_f32x4x4_neon_(float32x4_t const keys_f32x4[4],
                                                                       nk_f32_t const *gradients,
                                                                       nk_i32_t const *visible_begin,
                                                                       nk_i32_t const *visible_end, nk_i32_t position,
                                                                       float32x4_t accumulators_f32x4[4][4]) {
    for (nk_size_t row = 0; row < 4; row++) {
        if (position < visible_begin[row] || position >= visible_end[row]) continue;
        for (nk_size_t part = 0; part < 4; part++)
            accumulators_f32x4[row][part] = vfmaq_n_f32(accumulators_f32x4[row][part], keys_f32x4[part],
                                                        gradients[row]);
    }
}

/** dQ of four block rows over keys @p range_begin up to @p range_end: the staged score gradients of
 *  the four rows, one lane each, times F32 key rows, 16 channels at a time. Unless @p finite_keys,
 *  a row adds only the keys it sees wherever one of the four misses a key. */
NUMKONG_INLINE void nk_attention_backward_queries_f32x4x4_neon_(
    nk_f32_t const *keys, nk_size_t row_values, nk_size_t key_first, nk_size_t range_begin, nk_size_t range_end,
    nk_size_t depth, nk_f32_t const *score_gradients, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    int finite_keys, nk_size_t first_row, nk_f32_t *const query_gradient_rows[4]) {
    nk_size_t const rows = nk_attention_backward_rows_neon_k;
    int masked = 0;
    for (nk_size_t row = 0; !finite_keys && row < 4; row++)
        masked |= query_gradient_rows[row] &&
                  !nk_attention_backward_covered_serial_(visible_begin + first_row + row, visible_end + first_row + row,
                                                         1, range_begin, range_end);
    for (nk_size_t channel = 0; channel < depth; channel += 16) {
        // Empty parts read at the chunk's start, as a pointer past the row is not formed
        nk_size_t counts[4], offsets[4];
        float32x4_t accumulators_f32x4[4][4];
        for (nk_size_t part = 0; part < 4; part++)
            counts[part] = depth > channel + part * 4 ? depth - channel - part * 4 : 0,
            offsets[part] = counts[part] ? part * 4 : 0;
        for (nk_size_t row = 0; row < 4; row++)
            for (nk_size_t part = 0; part < 4; part++)
                accumulators_f32x4[row][part] =
                    query_gradient_rows[row]
                        ? vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_(
                              (nk_u32_t const *)query_gradient_rows[row] + channel + offsets[part], counts[part]))
                        : vdupq_n_f32(0);
        for (nk_size_t position = range_begin; masked && position < range_end; position++) {
            nk_u32_t const *key_row = (nk_u32_t const *)keys + (position - key_first) * row_values + channel;
            nk_f32_t const *gradients = score_gradients + (position - key_first) * rows + first_row;
            float32x4_t key_f32x4[4];
            for (nk_size_t part = 0; part < 4; part++)
                key_f32x4[part] = vreinterpretq_f32_u32(
                    nk_dots_load_b32x4_neon_(key_row + offsets[part], counts[part]));
            nk_attention_backward_queries_masked_f32x4x4_neon_(key_f32x4, gradients, visible_begin + first_row,
                                                               visible_end + first_row, (nk_i32_t)position,
                                                               accumulators_f32x4);
        }
        for (nk_size_t position = range_begin; !masked && position < range_end; position++) {
            nk_u32_t const *key_row = (nk_u32_t const *)keys + (position - key_first) * row_values + channel;
            float32x4_t const gradients_f32x4 = vld1q_f32(score_gradients + (position - key_first) * rows + first_row);
            for (nk_size_t part = 0; part < 4; part++) {
                float32x4_t const key_f32x4 = vreinterpretq_f32_u32(
                    nk_dots_load_b32x4_neon_(key_row + offsets[part], counts[part]));
                accumulators_f32x4[0][part] = vfmaq_laneq_f32(accumulators_f32x4[0][part], key_f32x4, gradients_f32x4,
                                                              0);
                accumulators_f32x4[1][part] = vfmaq_laneq_f32(accumulators_f32x4[1][part], key_f32x4, gradients_f32x4,
                                                              1);
                accumulators_f32x4[2][part] = vfmaq_laneq_f32(accumulators_f32x4[2][part], key_f32x4, gradients_f32x4,
                                                              2);
                accumulators_f32x4[3][part] = vfmaq_laneq_f32(accumulators_f32x4[3][part], key_f32x4, gradients_f32x4,
                                                              3);
            }
        }
        for (nk_size_t row = 0; row < 4; row++) {
            if (!query_gradient_rows[row]) continue;
            for (nk_size_t part = 0; part < 4 && counts[part]; part++)
                nk_dots_store_b32x4_neon_((nk_u32_t *)query_gradient_rows[row] + channel + part * 4,
                                          vreinterpretq_u32_f32(accumulators_f32x4[row][part]), counts[part]);
        }
    }
}

/** Copies the F32 dO row @p output_gradient_row into @p gradient_row, zeroed past @p depth to a
 *  multiple of 8, and returns D = dO · O against @p output_row. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_gradient_row_neon_(nk_f32_t const *output_gradient_row,
                                                                 nk_f32_t const *output_row, nk_size_t depth,
                                                                 nk_f32_t *gradient_row) {
    float32x4_t dot_f32x4 = vdupq_n_f32(0);
    for (nk_size_t channel = 0; channel < nk_size_round_up_to_multiple_(depth, 8); channel += 4) {
        nk_size_t const count = depth > channel ? depth - channel : 0, offset = count ? channel : 0;
        float32x4_t const gradient_f32x4 = vreinterpretq_f32_u32(
            nk_dots_load_b32x4_neon_((nk_u32_t const *)output_gradient_row + offset, count));
        dot_f32x4 = vfmaq_f32(
            dot_f32x4, gradient_f32x4,
            vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_((nk_u32_t const *)output_row + offset, count)));
        vst1q_f32(gradient_row + channel, gradient_f32x4);
    }
    return vaddvq_f32(dot_f32x4);
}

/** Multiplies @p count rows of @p width F32 values, @p stride_floats apart, by @p first and then by
 *  @p second: the tensor scales and plane bases block-scaled gradients take once summed. */
NUMKONG_INLINE void nk_attention_backward_scale_rows_neon_(nk_f32_t *rows, nk_size_t stride_floats, nk_size_t count,
                                                           nk_size_t width, nk_f32_t first, nk_f32_t second) {
    float32x4_t const first_f32x4 = vdupq_n_f32(first), second_f32x4 = vdupq_n_f32(second);
    for (nk_size_t row = 0; row < count; row++)
        for (nk_size_t channel = 0; channel < width; channel += 4) {
            nk_u32_t *target = (nk_u32_t *)rows + row * stride_floats + channel;
            float32x4_t const values_f32x4 = vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_(target, width - channel));
            nk_dots_store_b32x4_neon_(
                target, vreinterpretq_u32_f32(vmulq_f32(vmulq_f32(values_f32x4, first_f32x4), second_f32x4)),
                width - channel);
        }
}

/** 2 to the plane base @p exponent as two F32 factors whose product applies it in two exact steps:
 *  the power itself while it is normal, else 2 to the base plus the planes' headroom, then 2 to
 *  minus the headroom, as @c nk_scale_f32_serial_ rounds once but for results that flush. A plane
 *  exponent is normal, so its base sits at most the headroom below F32's smallest normal one. */
NUMKONG_INLINE void nk_attention_backward_powers_neon_(nk_i32_t exponent, nk_f32_t *high, nk_f32_t *low) {
    nk_i32_t const smallest_normal_exponent = 1 - nk_f32_exponent_serial_(NUMKONG_F32_MIN);
    int const deep = exponent < smallest_normal_exponent;
    *high = nk_scale_f32_serial_(1, deep ? exponent + nk_cross_scaled_headroom_k : exponent);
    *low = deep ? nk_scale_f32_serial_(1, -nk_cross_scaled_headroom_k) : 1;
}

/** The F32 Q rows of a backward block within @p scratch, which each dtype's driver stages before
 *  @c nk_attention_backward_block_f32_neon_ reads them. */
NUMKONG_INLINE nk_f32_t *nk_attention_backward_query_rows_neon_(nk_f32_t *scratch, nk_size_t depth) {
    return scratch + 2 * nk_size_round_up_to_multiple_(depth, 8) * nk_attention_backward_rows_neon_k;
}

/** Stages rows @p block_first up to @p block_first + @p live_rows of a task's flattened (head, row)
 *  grid as F32 dO rows beside the staged Q rows, dead rows of both zero, then both transposes;
 *  sets D = dO · O, each row's score multiplier @p score_scale times 2 to @p score_exponent and its
 *  query base, its power past F32's normal range kept apart for the scores, and the union of their
 *  visible keys clipped to @p key_begin up to @p key_end, empty when none. Rows that see none of
 *  them stage zeros. Q rows stay under their @p query_bases, when given, whose powers land in
 *  @p query_high and @p query_low for dK, and each row's O in @p output_rows. */
NUMKONG_INLINE void nk_attention_backward_rows_f32_neon_(
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t head_count, nk_size_t depth, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t first_token, nk_size_t first_head, nk_size_t row_count, nk_i64_t first_position, nk_size_t position_count,
    nk_diagonal_band_t band, nk_size_t block_first, nk_size_t live_rows, nk_size_t key_begin, nk_size_t key_end,
    nk_f32_t score_scale, nk_i32_t score_exponent, nk_i32_t const *query_bases, nk_f32_t *scratch,
    nk_f32_t **query_gradient_rows, nk_f32_t const **output_rows, nk_f32_t *query_high, nk_f32_t *query_low,
    nk_size_t *range_begin, nk_size_t *range_end) {
    nk_size_t const rows = nk_attention_backward_rows_neon_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_f32_t *queries_transposed = scratch, *gradients_transposed = queries_transposed + depth_padded * rows;
    nk_f32_t *query_rows = gradients_transposed + depth_padded * rows,
             *gradient_rows = query_rows + rows * depth_padded;
    nk_f32_t *log_sum_exp2 = gradient_rows + rows * depth_padded +
                             (nk_attention_backward_keys_neon_k + nk_attention_panel_neon_k) * rows;
    nk_f32_t *row_dots = log_sum_exp2 + rows;
    nk_i32_t *visible_begin = (nk_i32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_f32_t *row_scale2 = (nk_f32_t *)(visible_end + rows), *row_shifts = row_scale2 + rows;
    *range_begin = key_end, *range_end = key_begin;
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t *query_row = query_rows + row * depth_padded, *gradient_row = gradient_rows + row * depth_padded;
        nk_size_t visible_first = 0, visible_last = 0;
        nk_size_t const flat = block_first + row, row_index = flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count, token = first_token + row_index;
        query_gradient_rows[row] = 0, output_rows[row] = 0, query_high[row] = 1, query_low[row] = 1;
        row_dots[row] = 0, log_sum_exp2[row] = 0, row_scale2[row] = 0, row_shifts[row] = 1;
        if (row < live_rows)
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &visible_first,
                                        &visible_last);
        if (visible_first < key_begin) visible_first = key_begin;
        if (visible_last > key_end) visible_last = key_end;
        // Rows that see no key of the range stay zero, so their Q and dO never reach a tile
        if (visible_first >= visible_last) {
            visible_first = visible_last = 0;
            for (nk_size_t channel = 0; channel < depth_padded; channel += 4)
                vst1q_f32(query_row + channel, vdupq_n_f32(0)), vst1q_f32(gradient_row + channel, vdupq_n_f32(0));
        }
        else {
            nk_size_t const first_output = token * output_stride_floats + head_index * depth;
            row_dots[row] = nk_attention_backward_gradient_row_neon_(output_gradient + first_output,
                                                                     output + first_output, depth, gradient_row);
            nk_i32_t const query_base = query_bases ? query_bases[row] : 0;
            nk_i32_t const exponent = score_exponent + query_base;
            // Scores take 2 to the shift twice, so both multipliers stay normal F32 powers
            nk_i32_t const normal_exponent = exponent + nk_f32_exponent_serial_(score_scale);
            nk_i32_t const largest = nk_f32_exponent_serial_(NUMKONG_F32_MIN), smallest = 1 - largest;
            nk_i32_t const excess = normal_exponent > largest    ? normal_exponent - largest
                                    : normal_exponent < smallest ? normal_exponent - smallest
                                                                 : 0;
            nk_i32_t const kept = excess / 2, shift = excess - kept;
            row_scale2[row] = nk_scale_f32_serial_(score_scale, exponent - 2 * shift);
            row_shifts[row] = nk_scale_f32_serial_(1, shift);
            nk_attention_backward_powers_neon_(query_base, query_high + row, query_low + row);
            log_sum_exp2[row] = log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_;
            query_gradient_rows[row] = query_gradient + token * query_gradient_stride_floats + head_index * depth;
            output_rows[row] = output + first_output;
            *range_begin = nk_min_of_two(*range_begin, visible_first),
            *range_end = nk_max_of_two(*range_end, visible_last);
        }
        visible_begin[row] = (nk_i32_t)visible_first, visible_end[row] = (nk_i32_t)visible_last;
    }
    if (*range_begin >= *range_end) return;
    for (nk_size_t group = 0; group < rows; group += 4)
        for (nk_size_t channel = 0; channel < depth_padded; channel += 4) {
            uint32x4_t query_u32x4[4], gradient_u32x4[4];
            for (nk_size_t row = 0; row < 4; row++)
                query_u32x4[row] = vld1q_u32((nk_u32_t const *)query_rows + (group + row) * depth_padded + channel),
                gradient_u32x4[row] = vld1q_u32((nk_u32_t const *)gradient_rows + (group + row) * depth_padded +
                                                channel);
            nk_dots_transpose_b32x4x4_neon_(query_u32x4);
            nk_dots_transpose_b32x4x4_neon_(gradient_u32x4);
            for (nk_size_t lane = 0; lane < 4; lane++)
                vst1q_u32((nk_u32_t *)queries_transposed + (channel + lane) * rows + group, query_u32x4[lane]),
                    vst1q_u32((nk_u32_t *)gradients_transposed + (channel + lane) * rows + group, gradient_u32x4[lane]);
        }
}

/**
 *  @brief One 16-row block from @p block_first of task @p task_index's flattened (head, row) grid
 *      against keys @p key_begin up to @p key_end, whose F32 rows start at @p keys and @p values,
 *      @p row_values apart, adding into gradients zeroed by @c nk_attention_backward_zero_neon_.
 *
 *  Haswell's block order at 128 bits, once the caller staged the block's live Q rows as F32 at
 *  @c nk_attention_backward_query_rows_neon_: Sᵀ and dPᵀ take key and value channels by lane over
 *  transposed Q and dO, dV and dK add over the block's rows, and dQ adds over the staged score
 *  gradients of the whole range. Scores take @p score_scale times 2 to @p score_exponent and each
 *  row's entry of @p query_bases, when given, and dPᵀ 2 to @p value_exponent, so block-scaled
 *  callers fold their plane bases in as serial does; @p finite_keys tells whether the key rows of
 *  the range hold only finite values.
 */
NUMKONG_INLINE void nk_attention_backward_block_f32_neon_(
    void const *key_value_packed, nk_f32_t const *keys, nk_f32_t const *values, nk_size_t row_values, int finite_keys,
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_f32_t score_scale, nk_i32_t score_exponent,
    nk_i32_t const *query_bases, nk_i32_t value_exponent, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t block_first, nk_f32_t *scratch) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const position_count = key_lengths[segment_index];
    nk_size_t const row_count = query_offsets[segment_index + 1] - query_offsets[segment_index];
    nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth;
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const rows = nk_attention_backward_rows_neon_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_f32_t *queries_transposed = scratch, *gradients_transposed = queries_transposed + depth_padded * rows;
    nk_f32_t *query_rows = gradients_transposed + depth_padded * rows,
             *gradient_rows = query_rows + rows * depth_padded;
    nk_f32_t *weights = gradient_rows + rows * depth_padded;
    nk_f32_t *score_gradients = weights + nk_attention_backward_keys_neon_k * rows;
    nk_f32_t *log_sum_exp2 = score_gradients + nk_attention_panel_neon_k * rows;
    nk_f32_t *row_dots = log_sum_exp2 + rows;
    nk_i32_t *visible_begin = (nk_i32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_f32_t const *row_scale2 = (nk_f32_t const *)(visible_end + rows);
    nk_size_t const grid_rows = head_group_size * row_count;
    nk_f32_t product_high, product_low;
    nk_attention_backward_powers_neon_(value_exponent, &product_high, &product_low);
    nk_size_t const live_rows = grid_rows - block_first < rows ? grid_rows - block_first : rows;
    nk_size_t range_begin, range_end;
    nk_f32_t *query_gradient_rows[nk_attention_backward_rows_neon_k];
    nk_f32_t const *output_rows[nk_attention_backward_rows_neon_k];
    nk_f32_t query_high[nk_attention_backward_rows_neon_k], query_low[nk_attention_backward_rows_neon_k];
    nk_attention_backward_rows_f32_neon_(
        output, output_gradient, log_sum_exp, query_gradient, head_count, depth, output_stride, query_gradient_stride,
        query_offsets[segment_index], key_value_head_index * head_group_size, row_count, first_position, position_count,
        band, block_first, live_rows, key_begin, key_end, score_scale, score_exponent, query_bases, scratch,
        query_gradient_rows, output_rows, query_high, query_low, &range_begin, &range_end);
    if (range_begin >= range_end) return;
    int const finite_rows = nk_attention_backward_finite_f32_neon_(query_rows, 2 * rows * depth_padded);
    for (nk_size_t tile_first = range_begin; tile_first < range_end; tile_first += nk_attention_backward_keys_neon_k) {
        nk_size_t const tile_live = range_end - tile_first < nk_attention_backward_keys_neon_k
                                        ? range_end - tile_first
                                        : nk_attention_backward_keys_neon_k;
        nk_attention_backward_tile_f32x4x4_neon_(
            keys, values, row_values, tile_first, tile_live, key_begin, depth, live_rows, queries_transposed,
            gradients_transposed, query_rows, gradient_rows, log_sum_exp2, row_dots, visible_begin, visible_end, scale,
            row_scale2, product_high, product_low, query_high, query_low, output_rows, weights, score_gradients,
            key_gradient + first_gradient, value_gradient + first_gradient, gradient_stride_floats, finite_rows);
    }
    for (nk_size_t row = 0; row < live_rows; row += 4) {
        nk_f32_t *const four_rows[4] = {query_gradient_rows[row], query_gradient_rows[row + 1],
                                        query_gradient_rows[row + 2], query_gradient_rows[row + 3]};
        nk_attention_backward_queries_f32x4x4_neon_(keys, row_values, key_begin, range_begin, range_end, depth,
                                                    score_gradients, visible_begin, visible_end, finite_keys, row,
                                                    four_rows);
    }
}

/** BF16 attention backward of task @p task_index over keys @p key_begin up to @p key_end on NEON,
 *  whose F32 rows start at @p keys and @p values, @p row_values apart: each block's query rows
 *  widen to F32 for @c nk_attention_backward_block_f32_neon_. */
NUMKONG_INLINE void nk_attention_backward_keys_f32_neon_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *keys, nk_f32_t const *values,
    nk_size_t row_values, nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp,
    nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end, nk_f32_t *scratch) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_size_t const first_token = query_offsets[segment_index],
                    row_count = query_offsets[segment_index + 1] - first_token;
    nk_size_t const head_group_size = head_count / key_value_head_count, grid_rows = head_group_size * row_count;
    nk_size_t const rows = nk_attention_backward_rows_neon_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_f32_t *query_rows = nk_attention_backward_query_rows_neon_(scratch, depth);
    int const finite_keys = nk_attention_backward_finite_f32_neon_(keys, (key_end - key_begin) * row_values);
    for (nk_size_t block_first = 0; block_first < grid_rows; block_first += rows) {
        for (nk_size_t row = 0; row < rows && block_first + row < grid_rows; row++) {
            nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
            nk_size_t const head_index = key_value_head_index * head_group_size + flat / row_count;
            nk_attention_widen_bf16_neon_(
                (nk_byte_t const *)queries + token * query_stride + head_index * depth * sizeof(nk_bf16_t),
                query_rows + row * depth_padded, depth, depth_padded);
        }
        nk_attention_backward_block_f32_neon_(
            key_value_packed, keys, values, row_values, finite_keys, output, output_gradient, log_sum_exp,
            query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
            query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, 0, NUMKONG_NULL, 0,
            band, task_index, key_begin, key_end, block_first, scratch);
    }
}

/**
 *  @brief BF16 attention backward on NEON: per task, zeroes its gradient rows, then per 512-key
 *      panel runs @c nk_attention_backward_keys_f32_neon_ over F32 key and value rows.
 *
 *  Up to the depth limit, the pack's BF16 rows padded to 8 widen into the panel at @p rows, with
 *  the block scratch after it; past it the pack holds serial F32 rows, read in place, and @p rows
 *  is the block scratch alone. Every tier whose pack falls back to serial F32 rows runs this body.
 */
NUMKONG_INLINE void nk_attention_backward_bf16_neon_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_stride,
    nk_size_t output_stride, nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale,
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end, nk_f32_t *rows) {
    int const unpacks = depth <= nk_attention_max_depth_neon_k;
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const row_values = unpacks ? nk_size_round_up_to_multiple_(depth, 8) : depth;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_neon_k * row_values;
    nk_f32_t *scratch = unpacks ? values + nk_attention_panel_neon_k * row_values : rows;
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const head_bytes = slot_positions * row_values * (unpacks ? sizeof(nk_bf16_t) : sizeof(nk_f32_t));
        nk_byte_t const *keys_head = payload_base + payload_offsets[segment_index] +
                                     task_index % key_value_head_count * head_bytes;
        nk_byte_t const *values_head = keys_head + key_value_head_count * head_bytes;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_neon_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_neon_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_neon_k;
            if (unpacks)
                nk_attention_unpack_bf16_neon_(keys_head, values_head, depth, key_begin, key_end, keys, values);
            else keys = (nk_f32_t *)keys_head + key_begin * depth, values = (nk_f32_t *)values_head + key_begin * depth;
            nk_attention_backward_keys_f32_neon_(queries, key_value_packed, keys, values, row_values, output,
                                                 output_gradient, log_sum_exp, query_gradient, key_gradient,
                                                 value_gradient, head_count, depth, query_offsets, query_stride,
                                                 output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                                                 band, task_index, key_begin, key_end, scratch);
        }
    }
}

/** Multiplies the query gradient rows of task @p task_index by 2 to @p exponent, through
 *  @c nk_attention_backward_powers_neon_. */
NUMKONG_INLINE void nk_attention_backward_rebase_queries_neon_(void const *key_value_packed, nk_f32_t *query_gradient,
                                                               nk_size_t head_count, nk_size_t depth,
                                                               nk_u32_t const *query_offsets,
                                                               nk_size_t query_gradient_stride, nk_size_t task_index,
                                                               nk_i32_t exponent) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count,
                    segment_index = task_index / key_value_head_count;
    nk_size_t const group_values = head_count / key_value_head_count * depth;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_f32_t high, low;
    nk_attention_backward_powers_neon_(exponent, &high, &low);
    nk_attention_backward_scale_rows_neon_(
        query_gradient + query_offsets[segment_index] * query_gradient_stride_floats +
            task_index % key_value_head_count * group_values,
        query_gradient_stride_floats, query_offsets[segment_index + 1] - query_offsets[segment_index], group_values,
        high, low);
}

/** Decodes an NVFP4 row of @p depth elements, a multiple of 16, times their UE4M3 block scales and
 *  @p factor into F32 @p destination, 256 elements at a time; exact for a unit @p factor. */
NUMKONG_INLINE void nk_attention_widen_nvfp4_neon_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                   nk_f32_t factor, nk_f32_t *destination) {
    nk_align_(16) nk_f32_t block_scales[16];
    for (nk_size_t first = 0; first < depth; first += 256) {
        nk_size_t const count = depth - first < 256 ? depth - first : 256;
        nk_attention_ue4m3_row_to_f32_neon_(scales + first / 16, count, block_scales);
        for (nk_size_t block = 0; block * 16 < count; block++) {
            float16x8x2_t const values_f16x8x2 = nk_attention_e2m1x16_to_f16x8x2_neon_(codes + first / 2 + block * 8);
            nk_f32_t const block_scale = block_scales[block] * factor;
            nk_f32_t *block_values = destination + first + block * 16;
            vst1q_f32(block_values + 0, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(values_f16x8x2.val[0])), block_scale));
            vst1q_f32(block_values + 4, vmulq_n_f32(vcvt_high_f32_f16(values_f16x8x2.val[0]), block_scale));
            vst1q_f32(block_values + 8, vmulq_n_f32(vcvt_f32_f16(vget_low_f16(values_f16x8x2.val[1])), block_scale));
            vst1q_f32(block_values + 12, vmulq_n_f32(vcvt_high_f32_f16(values_f16x8x2.val[1]), block_scale));
        }
    }
}

/** Decodes the NVFP4 query rows of the block from @p block_first of a task's flattened (head, row)
 *  grid of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token,
 *  exactly into F32 @p query_rows. */
NUMKONG_INLINE void nk_attention_backward_stage_nvfp4_neon_(nk_nvfp4_cref_t const *queries, nk_size_t query_stride,
                                                            nk_size_t depth, nk_size_t first_token,
                                                            nk_size_t first_head, nk_size_t row_count,
                                                            nk_size_t block_first, nk_size_t grid_rows,
                                                            nk_f32_t *query_rows) {
    nk_size_t const query_scales_stride = query_stride / 8;
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_attention_widen_nvfp4_neon_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * depth / 2,
            (nk_u8_t const *)queries->scales + token * query_scales_stride + head_index * depth / 16, depth, 1,
            query_rows + row * depth);
    }
}

/**
 *  @brief NVFP4 attention backward on NEON over the pack's rows as stored, at every depth.
 *
 *  Per task, zeroes its gradient rows; per 512-key panel, decodes the keys exactly and the values
 *  times the value tensor scale into F32 rows at @p rows, then per block its query rows exactly,
 *  for @c nk_attention_backward_block_f32_neon_ under the forward's folded score scale. The query
 *  gradients take the key tensor scale once summed, as serial applies it, and the key gradients
 *  the query tensor scale once summed, where serial applies it to every term.
 */
NUMKONG_INLINE void nk_attention_backward_nvfp4_neon_(
    nk_nvfp4_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const row_bytes = depth / 2 + depth / 16;
    nk_size_t const head_group_size = head_count / key_value_head_count, block_rows = nk_attention_backward_rows_neon_k;
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_f32_t const query_tensor_scale = nk_cross_tensor_scale_serial_(queries->tensor_scale);
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(query_tensor_scale,
                                                                           header->key_tensor_scale);
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_neon_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_neon_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_neon_(scratch, depth);
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] + key_value_head_index * plane_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_neon_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_neon_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_neon_k;
            for (nk_size_t position = key_begin; position < key_end; position++) {
                nk_u8_t const *key_row = keys_plane + position * row_bytes,
                              *value_row = values_plane + position * row_bytes;
                nk_attention_widen_nvfp4_neon_(key_row, key_row + depth / 2, depth, 1,
                                               keys + (position - key_begin) * depth);
                nk_attention_widen_nvfp4_neon_(value_row, value_row + depth / 2, depth, header->value_tensor_scale,
                                               values + (position - key_begin) * depth);
            }
            int const finite_keys = nk_attention_backward_finite_f32_neon_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_nvfp4_neon_(queries, query_stride, depth, first_token,
                                                        key_value_head_index * head_group_size, row_count, block_first,
                                                        grid_rows, query_rows);
                nk_attention_backward_block_f32_neon_(
                    key_value_packed, keys, values, depth, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale,
                    scale * NUMKONG_F32_LOG2E_ * factor.mantissa, factor.exponent, NUMKONG_NULL, 0, band, task_index,
                    key_begin, key_end, block_first, scratch);
            }
        }
        nk_attention_backward_scale_rows_neon_(
            query_gradient + first_token * (query_gradient_stride / sizeof(nk_f32_t)) +
                key_value_head_index * head_group_size * depth,
            query_gradient_stride / sizeof(nk_f32_t), row_count, head_group_size * depth, header->key_tensor_scale, 1);
        nk_attention_backward_scale_rows_neon_(
            key_gradient + key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth,
            gradient_stride_floats, key_lengths[segment_index], depth, query_tensor_scale, 1);
    }
}

/** Rebases the MXFP4 query rows of the block from @p block_first of a task's (head, row) grid of
 *  @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token, into F32
 *  @p query_rows, each under its own plane base, stored to @p query_bases. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp4_neon_(nk_mxfp4_cref_t const *queries, nk_size_t query_stride,
                                                            nk_size_t depth, nk_size_t first_token,
                                                            nk_size_t first_head, nk_size_t row_count,
                                                            nk_size_t block_first, nk_size_t grid_rows,
                                                            nk_f32_t *query_rows, nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 32,
                    query_scales_stride = query_stride * blocks / codes_bytes;
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_rebase_row_mxfp4_neon_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            query_bases[row], query_rows + row * depth);
    }
}

/**
 *  @brief MXFP4 attention backward on NEON over the pack's cached rows, at every depth.
 *
 *  Per task, zeroes its gradient rows; per 512-key panel, rebases keys and values into F32 rows at
 *  @p rows under their planes' bases, as the forward and @c nk_attention_plane_mxfp4_serial_ read
 *  them, then per block rebases its query rows each under its own base, for the F32 block with
 *  that base and the key base folded into the row's score multiplier and the value base into dP.
 *  The query gradients take 2 to the key base last, as serial applies it.
 */
NUMKONG_INLINE void nk_attention_backward_mxfp4_neon_(
    nk_mxfp4_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, block_rows = nk_attention_backward_rows_neon_k;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_neon_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_neon_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_neon_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] + key_value_head_index * plane_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_neon_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_neon_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_neon_k;
            for (nk_size_t position = key_begin; position < key_end; position++) {
                nk_u8_t const *key_row = keys_plane + position * row_bytes,
                              *value_row = values_plane + position * row_bytes;
                nk_attention_rebase_row_mxfp4_neon_(key_row, key_row + codes_bytes, depth, key_base,
                                                    keys + (position - key_begin) * depth);
                nk_attention_rebase_row_mxfp4_neon_(value_row, value_row + codes_bytes, depth, value_base,
                                                    values + (position - key_begin) * depth);
            }
            int const finite_keys = nk_attention_backward_finite_f32_neon_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp4_neon_(queries, query_stride, depth, first_token,
                                                        key_value_head_index * head_group_size, row_count, block_first,
                                                        grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_neon_(
                    key_value_packed, keys, values, depth, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first, scratch);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

/** Rebases the MXFP6 E2M3 query rows of the block from @p block_first of a task's (head, row)
 *  grid of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token,
 *  into F32 @p query_rows, each under its own plane base, stored to @p query_bases. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp6e2m3_neon_(nk_mxfp6e2m3_cref_t const *queries,
                                                                nk_size_t query_stride, nk_size_t depth,
                                                                nk_size_t first_token, nk_size_t first_head,
                                                                nk_size_t row_count, nk_size_t block_first,
                                                                nk_size_t grid_rows, nk_f32_t *query_rows,
                                                                nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_rebase_row_mxfp6e2m3_neon_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            query_bases[row], query_rows + row * depth);
    }
}

/** @c nk_attention_backward_mxfp4_neon_ for MXFP6 E2M3, whose cached rows hold a byte per code. */
NUMKONG_INLINE void nk_attention_backward_mxfp6e2m3_neon_(
    nk_mxfp6e2m3_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, block_rows = nk_attention_backward_rows_neon_k;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_neon_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_neon_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_neon_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] + key_value_head_index * plane_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_neon_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_neon_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_neon_k;
            for (nk_size_t position = key_begin; position < key_end; position++) {
                nk_u8_t const *key_row = keys_plane + position * row_bytes,
                              *value_row = values_plane + position * row_bytes;
                nk_attention_rebase_row_mxfp6e2m3_neon_(key_row, key_row + codes_bytes, depth, key_base,
                                                        keys + (position - key_begin) * depth);
                nk_attention_rebase_row_mxfp6e2m3_neon_(value_row, value_row + codes_bytes, depth, value_base,
                                                        values + (position - key_begin) * depth);
            }
            int const finite_keys = nk_attention_backward_finite_f32_neon_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp6e2m3_neon_(queries, query_stride, depth, first_token,
                                                            key_value_head_index * head_group_size, row_count,
                                                            block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_neon_(
                    key_value_packed, keys, values, depth, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first, scratch);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

/** Rebases the MXFP6 E3M2 query rows of the block from @p block_first of a task's (head, row)
 *  grid of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token,
 *  into F32 @p query_rows, each under its own plane base, stored to @p query_bases. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp6e3m2_neon_(nk_mxfp6e3m2_cref_t const *queries,
                                                                nk_size_t query_stride, nk_size_t depth,
                                                                nk_size_t first_token, nk_size_t first_head,
                                                                nk_size_t row_count, nk_size_t block_first,
                                                                nk_size_t grid_rows, nk_f32_t *query_rows,
                                                                nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_rebase_row_mxfp6e3m2_neon_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            query_bases[row], query_rows + row * depth);
    }
}

/** @c nk_attention_backward_mxfp4_neon_ for MXFP6 E3M2, whose cached rows hold a byte per code. */
NUMKONG_INLINE void nk_attention_backward_mxfp6e3m2_neon_(
    nk_mxfp6e3m2_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, block_rows = nk_attention_backward_rows_neon_k;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_neon_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_neon_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_neon_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] + key_value_head_index * plane_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_neon_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_neon_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_neon_k;
            for (nk_size_t position = key_begin; position < key_end; position++) {
                nk_u8_t const *key_row = keys_plane + position * row_bytes,
                              *value_row = values_plane + position * row_bytes;
                nk_attention_rebase_row_mxfp6e3m2_neon_(key_row, key_row + codes_bytes, depth, key_base,
                                                        keys + (position - key_begin) * depth);
                nk_attention_rebase_row_mxfp6e3m2_neon_(value_row, value_row + codes_bytes, depth, value_base,
                                                        values + (position - key_begin) * depth);
            }
            int const finite_keys = nk_attention_backward_finite_f32_neon_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp6e3m2_neon_(queries, query_stride, depth, first_token,
                                                            key_value_head_index * head_group_size, row_count,
                                                            block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_neon_(
                    key_value_packed, keys, values, depth, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first, scratch);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

/** Rebases the MXFP8 E4M3 query rows of the block from @p block_first of a task's (head, row)
 *  grid of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token,
 *  into F32 @p query_rows, each under its own plane base, stored to @p query_bases. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp8e4m3_neon_(nk_mxfp8e4m3_cref_t const *queries,
                                                                nk_size_t query_stride, nk_size_t depth,
                                                                nk_size_t first_token, nk_size_t first_head,
                                                                nk_size_t row_count, nk_size_t block_first,
                                                                nk_size_t grid_rows, nk_f32_t *query_rows,
                                                                nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_rebase_row_mxfp8e4m3_neon_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            query_bases[row], query_rows + row * depth);
    }
}

/** @c nk_attention_backward_mxfp4_neon_ for MXFP8 E4M3, whose cached rows hold a byte per code. */
NUMKONG_INLINE void nk_attention_backward_mxfp8e4m3_neon_(
    nk_mxfp8e4m3_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, block_rows = nk_attention_backward_rows_neon_k;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_neon_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_neon_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_neon_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] + key_value_head_index * plane_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_neon_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_neon_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_neon_k;
            for (nk_size_t position = key_begin; position < key_end; position++) {
                nk_u8_t const *key_row = keys_plane + position * row_bytes,
                              *value_row = values_plane + position * row_bytes;
                nk_attention_rebase_row_mxfp8e4m3_neon_(key_row, key_row + codes_bytes, depth, key_base,
                                                        keys + (position - key_begin) * depth);
                nk_attention_rebase_row_mxfp8e4m3_neon_(value_row, value_row + codes_bytes, depth, value_base,
                                                        values + (position - key_begin) * depth);
            }
            int const finite_keys = nk_attention_backward_finite_f32_neon_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp8e4m3_neon_(queries, query_stride, depth, first_token,
                                                            key_value_head_index * head_group_size, row_count,
                                                            block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_neon_(
                    key_value_packed, keys, values, depth, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first, scratch);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

/** Rebases the MXFP8 E5M2 query rows of the block from @p block_first of a task's (head, row)
 *  grid of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token,
 *  into F32 @p query_rows, each under its own plane base, stored to @p query_bases. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp8e5m2_neon_(nk_mxfp8e5m2_cref_t const *queries,
                                                                nk_size_t query_stride, nk_size_t depth,
                                                                nk_size_t first_token, nk_size_t first_head,
                                                                nk_size_t row_count, nk_size_t block_first,
                                                                nk_size_t grid_rows, nk_f32_t *query_rows,
                                                                nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_rebase_row_mxfp8e5m2_neon_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            query_bases[row], query_rows + row * depth);
    }
}

/** @c nk_attention_backward_mxfp4_neon_ for MXFP8 E5M2, whose cached rows hold a byte per code. */
NUMKONG_INLINE void nk_attention_backward_mxfp8e5m2_neon_(
    nk_mxfp8e5m2_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, block_rows = nk_attention_backward_rows_neon_k;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_neon_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_neon_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_neon_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] + key_value_head_index * plane_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_neon_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_neon_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_neon_k;
            for (nk_size_t position = key_begin; position < key_end; position++) {
                nk_u8_t const *key_row = keys_plane + position * row_bytes,
                              *value_row = values_plane + position * row_bytes;
                nk_attention_rebase_row_mxfp8e5m2_neon_(key_row, key_row + codes_bytes, depth, key_base,
                                                        keys + (position - key_begin) * depth);
                nk_attention_rebase_row_mxfp8e5m2_neon_(value_row, value_row + codes_bytes, depth, value_base,
                                                        values + (position - key_begin) * depth);
            }
            int const finite_keys = nk_attention_backward_finite_f32_neon_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp8e5m2_neon_(queries, query_stride, depth, first_token,
                                                            key_value_head_index * head_group_size, row_count,
                                                            block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_neon_(
                    key_value_packed, keys, values, depth, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first, scratch);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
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

#if NUMKONG_TARGET_NEON
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Planes keep the raw BF16 encoding, past the NEON depths in serial F32
    bytes = depth > nk_attention_max_depth_neon_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_bf16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_neon(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_bf16_t const *keys,
                                                    nk_size_t key_stride, nk_bf16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_neon_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, padded_row_bytes, nk_cap_neon_k);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);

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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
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

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_neon_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_bf16_neon_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                     key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                     output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                     tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_neon_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_f16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Planes keep the raw F16 encoding, past the NEON depths in serial F32
    bytes = depth > nk_attention_max_depth_neon_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_f16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_neon(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_f16_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                   nk_f16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_f16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                      segment_count, key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                      nk_cap_neon_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, padded_row_bytes, nk_cap_neon_k);
    nk_byte_t *payload_base = (nk_byte_t *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                              nk_attention_pack_directory_size_(segment_count);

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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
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
            nk_byte_t const *keys_plane = (nk_byte_t const *)payload_base + payload_offsets[segment_idx] +
                                          (head_idx / head_group_size) * plane_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;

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
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Planes store the exact F16 widening of the E4M3 inputs, past the NEON depths in serial F32
    bytes = depth > nk_attention_max_depth_neon_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_f16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_neon(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_e4m3_t const *keys,
                                                    nk_size_t key_stride, nk_e4m3_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_neon_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, padded_row_bytes, nk_cap_neon_k);
    nk_byte_t *payload_base = (nk_byte_t *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                              nk_attention_pack_directory_size_(segment_count);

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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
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
            nk_byte_t const *keys_plane = (nk_byte_t const *)payload_base + payload_offsets[segment_idx] +
                                          (head_idx / head_group_size) * plane_bytes;
            nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;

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
                                                       nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_I8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Planes keep the raw I8 rows, channels padded to the 16-byte loads
    bytes = depth > nk_attention_max_depth_neon_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth)
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           nk_size_round_up_to_multiple_(depth, 16));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_neon(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                  nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                  nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neon_k) {
        nk_attention_pack_i8_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                     key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_neon_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, depth_padded, nk_cap_neon_k);
    nk_byte_t *payload_base = (nk_byte_t *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                              nk_attention_pack_directory_size_(segment_count);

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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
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

/** Prepares the @p group_rows NVFP4 query rows of @p row_tokens and @p row_heads: each decoded to
 *  F32, its output zeroed, its softmax state reset and its band of keys found, each token's @p band
 *  position @p position_offset past its index. Returns the first key any of them sees; their last
 *  is @p key_ends at the last row, as the band only moves forward. */
NUMKONG_INLINE nk_size_t nk_attention_nvfp4_group_rows_neon_(
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, nk_size_t query_scales_stride, nk_size_t depth,
    nk_size_t const *row_tokens, nk_size_t const *row_heads, nk_size_t group_rows, nk_diagonal_band_t band,
    nk_i64_t position_offset, nk_size_t position_count, nk_f32_t (*query_rows)[nk_attention_max_depth_neon_k],
    nk_f32_t (*output_rows)[nk_attention_max_depth_neon_k], nk_f32_t *running_max2, nk_f32_t *running_sum,
    nk_size_t *key_begins, nk_size_t *key_ends) {
    nk_size_t group_key_begin = position_count;
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        nk_attention_nvfp4_row_to_f32_neon_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_idx * depth / 2,
            (nk_u8_t const *)queries->scales + token * query_scales_stride + head_idx * depth / 16,
            query_rows[group_row], depth);
        nk_attention_zero_row_neon_(output_rows[group_row], depth);
        running_max2[group_row] = NUMKONG_F32_MIN, running_sum[group_row] = 0;
        nk_diagonal_band_row_range_(band, position_offset + (nk_i64_t)token, position_count, &key_begins[group_row],
                                    &key_ends[group_row]);
        if (key_begins[group_row] < key_ends[group_row])
            group_key_begin = nk_min_of_two(group_key_begin, key_begins[group_row]);
    }
    return group_key_begin;
}

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_NVFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as stored, codes then block scales, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth / 2 + depth / 16);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_neon(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 16 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    nk_status_t const tensor_scales = nk_attention_append_tensor_scales_serial_(keys, values, key_value_packed);
    if (tensor_scales != nk_success_k) return tensor_scales;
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

/** Attends the @p group_rows NVFP4 query rows of @p row_tokens and @p row_heads, whose heads
 *  share one cached key and value plane pair, each token at key position @p position_offset past
 *  its index: each 32-key tile widens to F32 once for every row, then it stores the outputs and
 *  log-sum-exps of every row. */
NUMKONG_INLINE void nk_attention_group_nvfp4_neon_(nk_nvfp4_cref_t const *queries, nk_size_t query_stride,
                                                   nk_size_t query_scales_stride, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t const *row_tokens, nk_size_t const *row_heads,
                                                   nk_size_t group_rows, nk_u8_t const *keys_plane,
                                                   nk_u8_t const *values_plane, nk_size_t row_bytes, nk_f32_t scale2,
                                                   nk_f32_t value_tensor_scale, nk_diagonal_band_t band,
                                                   nk_i64_t position_offset, nk_size_t position_count, nk_f32_t *output,
                                                   nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_nvfp4_tile_neon_k;
    nk_align_(64) nk_f32_t query_rows[nk_attention_nvfp4_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_nvfp4_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t keys_tile[nk_attention_nvfp4_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t values_tile[nk_attention_nvfp4_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_nvfp4_tile_neon_k];
    nk_f32_t running_max2[nk_attention_nvfp4_rows_neon_k], running_sum[nk_attention_nvfp4_rows_neon_k];
    nk_size_t key_begins[nk_attention_nvfp4_rows_neon_k], key_ends[nk_attention_nvfp4_rows_neon_k];
    nk_size_t const group_key_begin = nk_attention_nvfp4_group_rows_neon_(
        queries, query_stride, query_scales_stride, depth, row_tokens, row_heads, group_rows, band, position_offset,
        position_count, query_rows, output_rows, running_max2, running_sum, key_begins, key_ends);
    nk_size_t const group_key_end = key_ends[group_rows - 1];
    for (nk_size_t tile_start = group_key_begin; tile_start < group_key_end; tile_start += tile_capacity) {
        nk_size_t const tile_length = nk_min_of_two(tile_capacity, group_key_end - tile_start);
        // Each key and value row widens to F32 once, then serves every query row of the group
        for (nk_size_t position_idx = 0; position_idx < tile_length; position_idx++) {
            nk_u8_t const *key_row = keys_plane + (tile_start + position_idx) * row_bytes;
            nk_u8_t const *value_row = values_plane + (tile_start + position_idx) * row_bytes;
            nk_attention_nvfp4_row_to_f32_neon_(key_row, key_row + depth / 2, keys_tile + position_idx * depth, depth);
            nk_attention_nvfp4_row_to_f32_neon_(value_row, value_row + depth / 2, values_tile + position_idx * depth,
                                                depth);
        }
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
            nk_size_t const first = nk_max_of_two(tile_start, key_begins[group_row]);
            nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_ends[group_row]);
            if (first >= last) continue;
            nk_attention_scores_panel_f32_neon_(query_rows[group_row], scores, keys_tile + (first - tile_start) * depth,
                                                last - first, depth);
            nk_f32_t const correction = nk_attention_softmax_panel_neon_(
                scores, last - first, scale2, &running_max2[group_row], &running_sum[group_row]);
            nk_attention_scale_row_neon_(output_rows[group_row], depth, correction);
            nk_attention_weighted_sum_f32_neon_(output_rows[group_row], scores,
                                                values_tile + (first - tile_start) * depth, last - first, depth);
        }
    }
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        nk_f32_t const sum = running_sum[group_row];
        nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
        // The partition divides first, so a tensor scale near F32's smallest keeps its outputs
        nk_attention_store_row_neon_(output_row, output_rows[group_row], depth, sum > 0 ? 1 / sum : 0);
        nk_attention_store_row_neon_(output_row, output_row, depth, value_tensor_scale);
        if (log_sum_exp)
            log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2[group_row], sum);
    }
}

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_size_t const query_scales_stride = query_stride / 8;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const row_bytes = depth / 2 + depth / 16;
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(
        nk_cross_tensor_scale_serial_(queries->tensor_scale), header->key_tensor_scale);
    // The power of two folds in exactly, so scores round as serial ones do unless subnormal
    nk_f32_t const scale2 = nk_scale_f32_serial_(scale * NUMKONG_F32_LOG2E_ * factor.mantissa, factor.exponent);
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    for (nk_size_t key_value_head_idx = 0; key_value_head_idx < key_value_head_count && tasks_begin < tasks_end;
         key_value_head_idx++) {
        nk_size_t const head_first = key_value_head_idx * head_group_size, head_end = head_first + head_group_size;
        // Tokens any head of the group attends: its last head starts them, its first head ends them
        nk_size_t const token_first = (tasks_begin + head_count - head_end) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_first) / head_count;
        for (nk_size_t segment_idx = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_idx < segment_count && query_offsets[segment_idx] < token_end; segment_idx++) {
            nk_size_t const query_first = query_offsets[segment_idx], query_end = query_offsets[segment_idx + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            nk_size_t const position_count = key_lengths[segment_idx];
            nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_idx) * row_bytes;
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_u8_t const *keys_plane = (nk_u8_t const *)payload_base + payload_offsets[segment_idx] +
                                        key_value_head_idx * plane_bytes;
            nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
            nk_size_t row_tokens[nk_attention_nvfp4_rows_neon_k], row_heads[nk_attention_nvfp4_rows_neon_k], group_rows;
            for (nk_size_t cursor = row_begin * head_group_size;
                 (group_rows = nk_attention_group_tasks_neon_(
                      query_first, head_first, head_group_size, head_count, tasks_begin, tasks_end,
                      row_end * head_group_size, nk_attention_nvfp4_rows_neon_k, &cursor, row_tokens, row_heads)) != 0;)
                nk_attention_group_nvfp4_neon_(
                    queries, query_stride, query_scales_stride, head_count, depth, row_tokens, row_heads, group_rows,
                    keys_plane, values_plane, row_bytes, scale2, header->value_tensor_scale, band,
                    first_position - (nk_i64_t)query_first, position_count, output, output_stride_floats, log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_nvfp4_neon_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                      key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                      output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                      tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth / 2) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_neon(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_mxfp4_cref_t const *keys,
                                                     nk_size_t key_stride, nk_mxfp4_cref_t const *values,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_mxfp4_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                    key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_neon_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                       nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

/** Attends the @p group_rows MXFP4 query rows of @p row_tokens and @p row_heads, whose heads
 *  share one cached key and value plane pair, each token at key position @p position_offset past
 *  its index: each 32-key tile widens to BF16 once for every row, then it stores the outputs and
 *  log-sum-exps of every row. */
NUMKONG_INLINE void nk_attention_group_mxfp4_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_mx_tile_neon_k];
    nk_u8_t const *query_row_codes[nk_attention_mx_rows_neon_k], *query_row_scales[nk_attention_mx_rows_neon_k];
    nk_f32_t rebased_scale2[nk_attention_mx_rows_neon_k], running_max2[nk_attention_mx_rows_neon_k],
        running_sum[nk_attention_mx_rows_neon_k];
    nk_size_t key_begins[nk_attention_mx_rows_neon_k], key_ends[nk_attention_mx_rows_neon_k];
    int rebased_scores[nk_attention_mx_rows_neon_k];
    nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
    nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
    nk_size_t group_key_begin, group_key_end;
    int const group_rebased = nk_attention_group_rows_mxfp4_neon_(
        query_codes, query_scales, query_stride, query_scales_stride, depth, row_tokens, row_heads, group_rows,
        key_exponent, key_base, scale2, band, position_offset, position_count, query_row_codes, query_row_scales,
        rebased_scale2, rebased_scores, rebased, NUMKONG_NULL, output_rows, running_max2, running_sum, key_begins,
        key_ends, &group_key_begin, &group_key_end);
    for (nk_size_t tile_start = group_key_begin; tile_start < group_key_end; tile_start += tile_capacity) {
        nk_size_t const tile_length = nk_min_of_two(tile_capacity, group_key_end - tile_start);
        nk_byte_t const *keys_rows = keys_plane + tile_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + tile_start * row_bytes;
        // Each key and value tile widens once, then serves every query row of the group
        if (group_rebased)
            nk_attention_widen_rows_mxfp4_neon_(keys_rows, row_bytes, tile_length, depth, key_base, keys_tile);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_widen_rows_mxfp4_neon_(values_rows, row_bytes, tile_length, depth, value_base, values_tile);
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_tile_mxfp4_neon_(
                rebased[group_row], query_row_codes[group_row], query_row_scales[group_row], rebased_scores[group_row],
                rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile, values_tile, tile_start,
                tile_length, key_begins[group_row], key_ends[group_row], key_exponent, value_exponent, depth, row_bytes,
                scores, output_rows[group_row], &running_max2[group_row], &running_sum[group_row]);
    }
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                            output_rows[group_row], depth,
                                            running_sum[group_row] > 0 ? 1 / running_sum[group_row] : 0, value_base);
        if (log_sum_exp)
            log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2[group_row],
                                                                                          running_sum[group_row]);
    }
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const row_bytes = (depth / 2) + depth / 32;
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

    for (nk_size_t key_value_head_idx = 0; key_value_head_idx < key_value_head_count && tasks_begin < tasks_end;
         key_value_head_idx++) {
        nk_size_t const head_first = key_value_head_idx * head_group_size, head_end = head_first + head_group_size;
        // Tokens any head of the group attends: its last head starts them, its first head ends them
        nk_size_t const token_first = (tasks_begin + head_count - head_end) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_first) / head_count;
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
            nk_size_t row_tokens[nk_attention_mx_rows_neon_k], row_heads[nk_attention_mx_rows_neon_k], group_rows;
            for (nk_size_t cursor = row_begin * head_group_size;
                 (group_rows = nk_attention_group_tasks_neon_(
                      query_first, head_first, head_group_size, head_count, tasks_begin, tasks_end,
                      row_end * head_group_size, nk_attention_mx_rows_neon_k, &cursor, row_tokens, row_heads)) != 0;)
                nk_attention_group_mxfp4_neon_(query_codes, query_scales, query_stride, query_scales_stride, head_count,
                                               depth, row_tokens, row_heads, group_rows, keys_plane, values_plane,
                                               row_bytes, key_exponent, value_exponent, scale2, band,
                                               first_position - (nk_i64_t)query_first, position_count, output,
                                               output_stride_floats, log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp4_neon_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                      key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                      output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                      tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_mxfp6e2m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp6e2m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

/** Attends the @p group_rows MXFP6E2M3 query rows of @p row_tokens and @p row_heads, whose heads
 *  share one cached key and value plane pair, each token at key position @p position_offset past
 *  its index: each 32-key tile widens to BF16 once for every row, then it stores the outputs and
 *  log-sum-exps of every row. */
NUMKONG_INLINE void nk_attention_group_mxfp6e2m3_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_mx_tile_neon_k];
    nk_u8_t const *query_row_codes[nk_attention_mx_rows_neon_k], *query_row_scales[nk_attention_mx_rows_neon_k];
    nk_f32_t rebased_scale2[nk_attention_mx_rows_neon_k], running_max2[nk_attention_mx_rows_neon_k],
        running_sum[nk_attention_mx_rows_neon_k];
    nk_size_t key_begins[nk_attention_mx_rows_neon_k], key_ends[nk_attention_mx_rows_neon_k];
    int rebased_scores[nk_attention_mx_rows_neon_k];
    nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
    nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
    nk_size_t group_key_begin, group_key_end;
    int const group_rebased = nk_attention_group_rows_mxfp6e2m3_neon_(
        query_codes, query_scales, query_stride, query_scales_stride, depth, row_tokens, row_heads, group_rows,
        key_exponent, key_base, scale2, band, position_offset, position_count, query_row_codes, query_row_scales,
        rebased_scale2, rebased_scores, rebased, NUMKONG_NULL, output_rows, running_max2, running_sum, key_begins,
        key_ends, &group_key_begin, &group_key_end);
    for (nk_size_t tile_start = group_key_begin; tile_start < group_key_end; tile_start += tile_capacity) {
        nk_size_t const tile_length = nk_min_of_two(tile_capacity, group_key_end - tile_start);
        nk_byte_t const *keys_rows = keys_plane + tile_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + tile_start * row_bytes;
        // Each key and value tile widens once, then serves every query row of the group
        if (group_rebased)
            nk_attention_widen_rows_mxfp6e2m3_neon_(keys_rows, row_bytes, tile_length, depth, key_base, keys_tile);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_widen_rows_mxfp6e2m3_neon_(values_rows, row_bytes, tile_length, depth, value_base,
                                                    values_tile);
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_tile_mxfp6e2m3_neon_(
                rebased[group_row], query_row_codes[group_row], query_row_scales[group_row], rebased_scores[group_row],
                rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile, values_tile, tile_start,
                tile_length, key_begins[group_row], key_ends[group_row], key_exponent, value_exponent, depth, row_bytes,
                scores, output_rows[group_row], &running_max2[group_row], &running_sum[group_row]);
    }
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                            output_rows[group_row], depth,
                                            running_sum[group_row] > 0 ? 1 / running_sum[group_row] : 0, value_base);
        if (log_sum_exp)
            log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2[group_row],
                                                                                          running_sum[group_row]);
    }
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const row_bytes = (depth) + depth / 32;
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

    for (nk_size_t key_value_head_idx = 0; key_value_head_idx < key_value_head_count && tasks_begin < tasks_end;
         key_value_head_idx++) {
        nk_size_t const head_first = key_value_head_idx * head_group_size, head_end = head_first + head_group_size;
        // Tokens any head of the group attends: its last head starts them, its first head ends them
        nk_size_t const token_first = (tasks_begin + head_count - head_end) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_first) / head_count;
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
            nk_size_t row_tokens[nk_attention_mx_rows_neon_k], row_heads[nk_attention_mx_rows_neon_k], group_rows;
            for (nk_size_t cursor = row_begin * head_group_size;
                 (group_rows = nk_attention_group_tasks_neon_(
                      query_first, head_first, head_group_size, head_count, tasks_begin, tasks_end,
                      row_end * head_group_size, nk_attention_mx_rows_neon_k, &cursor, row_tokens, row_heads)) != 0;)
                nk_attention_group_mxfp6e2m3_neon_(query_codes, query_scales, query_stride, query_scales_stride,
                                                   head_count, depth, row_tokens, row_heads, group_rows, keys_plane,
                                                   values_plane, row_bytes, key_exponent, value_exponent, scale2, band,
                                                   first_position - (nk_i64_t)query_first, position_count, output,
                                                   output_stride_floats, log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp6e2m3_neon_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_mxfp6e3m2_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp6e3m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

/** Attends the @p group_rows MXFP6E3M2 query rows of @p row_tokens and @p row_heads, whose heads
 *  share one cached key and value plane pair, each token at key position @p position_offset past
 *  its index: each 32-key tile widens to BF16 once for every row, then it stores the outputs and
 *  log-sum-exps of every row. */
NUMKONG_INLINE void nk_attention_group_mxfp6e3m2_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_mx_tile_neon_k];
    nk_u8_t const *query_row_codes[nk_attention_mx_rows_neon_k], *query_row_scales[nk_attention_mx_rows_neon_k];
    nk_f32_t rebased_scale2[nk_attention_mx_rows_neon_k], running_max2[nk_attention_mx_rows_neon_k],
        running_sum[nk_attention_mx_rows_neon_k];
    nk_size_t key_begins[nk_attention_mx_rows_neon_k], key_ends[nk_attention_mx_rows_neon_k];
    int rebased_scores[nk_attention_mx_rows_neon_k];
    nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
    nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
    nk_size_t group_key_begin, group_key_end;
    int const group_rebased = nk_attention_group_rows_mxfp6e3m2_neon_(
        query_codes, query_scales, query_stride, query_scales_stride, depth, row_tokens, row_heads, group_rows,
        key_exponent, key_base, scale2, band, position_offset, position_count, query_row_codes, query_row_scales,
        rebased_scale2, rebased_scores, rebased, NUMKONG_NULL, output_rows, running_max2, running_sum, key_begins,
        key_ends, &group_key_begin, &group_key_end);
    for (nk_size_t tile_start = group_key_begin; tile_start < group_key_end; tile_start += tile_capacity) {
        nk_size_t const tile_length = nk_min_of_two(tile_capacity, group_key_end - tile_start);
        nk_byte_t const *keys_rows = keys_plane + tile_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + tile_start * row_bytes;
        // Each key and value tile widens once, then serves every query row of the group
        if (group_rebased)
            nk_attention_widen_rows_mxfp6e3m2_neon_(keys_rows, row_bytes, tile_length, depth, key_base, keys_tile);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_widen_rows_mxfp6e3m2_neon_(values_rows, row_bytes, tile_length, depth, value_base,
                                                    values_tile);
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_tile_mxfp6e3m2_neon_(
                rebased[group_row], query_row_codes[group_row], query_row_scales[group_row], rebased_scores[group_row],
                rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile, values_tile, tile_start,
                tile_length, key_begins[group_row], key_ends[group_row], key_exponent, value_exponent, depth, row_bytes,
                scores, output_rows[group_row], &running_max2[group_row], &running_sum[group_row]);
    }
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                            output_rows[group_row], depth,
                                            running_sum[group_row] > 0 ? 1 / running_sum[group_row] : 0, value_base);
        if (log_sum_exp)
            log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2[group_row],
                                                                                          running_sum[group_row]);
    }
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const row_bytes = (depth) + depth / 32;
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

    for (nk_size_t key_value_head_idx = 0; key_value_head_idx < key_value_head_count && tasks_begin < tasks_end;
         key_value_head_idx++) {
        nk_size_t const head_first = key_value_head_idx * head_group_size, head_end = head_first + head_group_size;
        // Tokens any head of the group attends: its last head starts them, its first head ends them
        nk_size_t const token_first = (tasks_begin + head_count - head_end) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_first) / head_count;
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
            nk_size_t row_tokens[nk_attention_mx_rows_neon_k], row_heads[nk_attention_mx_rows_neon_k], group_rows;
            for (nk_size_t cursor = row_begin * head_group_size;
                 (group_rows = nk_attention_group_tasks_neon_(
                      query_first, head_first, head_group_size, head_count, tasks_begin, tasks_end,
                      row_end * head_group_size, nk_attention_mx_rows_neon_k, &cursor, row_tokens, row_heads)) != 0;)
                nk_attention_group_mxfp6e3m2_neon_(query_codes, query_scales, query_stride, query_scales_stride,
                                                   head_count, depth, row_tokens, row_heads, group_rows, keys_plane,
                                                   values_plane, row_bytes, key_exponent, value_exponent, scale2, band,
                                                   first_position - (nk_i64_t)query_first, position_count, output,
                                                   output_stride_floats, log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp6e3m2_neon_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_mxfp8e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp8e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

/** Attends the @p group_rows MXFP8E4M3 query rows of @p row_tokens and @p row_heads, whose heads
 *  share one cached key and value plane pair, each token at key position @p position_offset past
 *  its index: each 32-key tile widens to BF16 once for every row, then it stores the outputs and
 *  log-sum-exps of every row. */
NUMKONG_INLINE void nk_attention_group_mxfp8e4m3_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_mx_tile_neon_k];
    nk_u8_t const *query_row_codes[nk_attention_mx_rows_neon_k], *query_row_scales[nk_attention_mx_rows_neon_k];
    nk_f32_t rebased_scale2[nk_attention_mx_rows_neon_k], running_max2[nk_attention_mx_rows_neon_k],
        running_sum[nk_attention_mx_rows_neon_k];
    nk_size_t key_begins[nk_attention_mx_rows_neon_k], key_ends[nk_attention_mx_rows_neon_k];
    int rebased_scores[nk_attention_mx_rows_neon_k];
    nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
    nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
    nk_size_t group_key_begin, group_key_end;
    int const group_rebased = nk_attention_group_rows_mxfp8e4m3_neon_(
        query_codes, query_scales, query_stride, query_scales_stride, depth, row_tokens, row_heads, group_rows,
        key_exponent, key_base, scale2, band, position_offset, position_count, query_row_codes, query_row_scales,
        rebased_scale2, rebased_scores, rebased, NUMKONG_NULL, output_rows, running_max2, running_sum, key_begins,
        key_ends, &group_key_begin, &group_key_end);
    for (nk_size_t tile_start = group_key_begin; tile_start < group_key_end; tile_start += tile_capacity) {
        nk_size_t const tile_length = nk_min_of_two(tile_capacity, group_key_end - tile_start);
        nk_byte_t const *keys_rows = keys_plane + tile_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + tile_start * row_bytes;
        // Each key and value tile widens once, then serves every query row of the group
        if (group_rebased)
            nk_attention_widen_rows_mxfp8e4m3_neon_(keys_rows, row_bytes, tile_length, depth, key_base, keys_tile);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_widen_rows_mxfp8e4m3_neon_(values_rows, row_bytes, tile_length, depth, value_base,
                                                    values_tile);
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_tile_mxfp8e4m3_neon_(
                rebased[group_row], query_row_codes[group_row], query_row_scales[group_row], rebased_scores[group_row],
                rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile, values_tile, tile_start,
                tile_length, key_begins[group_row], key_ends[group_row], key_exponent, value_exponent, depth, row_bytes,
                scores, output_rows[group_row], &running_max2[group_row], &running_sum[group_row]);
    }
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                            output_rows[group_row], depth,
                                            running_sum[group_row] > 0 ? 1 / running_sum[group_row] : 0, value_base);
        if (log_sum_exp)
            log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2[group_row],
                                                                                          running_sum[group_row]);
    }
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const row_bytes = (depth) + depth / 32;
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

    for (nk_size_t key_value_head_idx = 0; key_value_head_idx < key_value_head_count && tasks_begin < tasks_end;
         key_value_head_idx++) {
        nk_size_t const head_first = key_value_head_idx * head_group_size, head_end = head_first + head_group_size;
        // Tokens any head of the group attends: its last head starts them, its first head ends them
        nk_size_t const token_first = (tasks_begin + head_count - head_end) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_first) / head_count;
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
            nk_size_t row_tokens[nk_attention_mx_rows_neon_k], row_heads[nk_attention_mx_rows_neon_k], group_rows;
            for (nk_size_t cursor = row_begin * head_group_size;
                 (group_rows = nk_attention_group_tasks_neon_(
                      query_first, head_first, head_group_size, head_count, tasks_begin, tasks_end,
                      row_end * head_group_size, nk_attention_mx_rows_neon_k, &cursor, row_tokens, row_heads)) != 0;)
                nk_attention_group_mxfp8e4m3_neon_(query_codes, query_scales, query_stride, query_scales_stride,
                                                   head_count, depth, row_tokens, row_heads, group_rows, keys_plane,
                                                   values_plane, row_bytes, key_exponent, value_exponent, scale2, band,
                                                   first_position - (nk_i64_t)query_first, position_count, output,
                                                   output_stride_floats, log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp8e4m3_neon_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_neon(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_neon(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_neon(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_mxfp8e5m2_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_neon_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp8e5m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

/** Attends the @p group_rows MXFP8E5M2 query rows of @p row_tokens and @p row_heads, whose heads
 *  share one cached key and value plane pair, each token at key position @p position_offset past
 *  its index: each 32-key tile widens to BF16 once for every row, then it stores the outputs and
 *  log-sum-exps of every row. */
NUMKONG_INLINE void nk_attention_group_mxfp8e5m2_neon_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neon_k];
    nk_align_(64) nk_f32_t scores[nk_attention_mx_tile_neon_k];
    nk_u8_t const *query_row_codes[nk_attention_mx_rows_neon_k], *query_row_scales[nk_attention_mx_rows_neon_k];
    nk_f32_t rebased_scale2[nk_attention_mx_rows_neon_k], running_max2[nk_attention_mx_rows_neon_k],
        running_sum[nk_attention_mx_rows_neon_k];
    nk_size_t key_begins[nk_attention_mx_rows_neon_k], key_ends[nk_attention_mx_rows_neon_k];
    int rebased_scores[nk_attention_mx_rows_neon_k];
    nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent);
    nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
    nk_size_t group_key_begin, group_key_end;
    int const group_rebased = nk_attention_group_rows_mxfp8e5m2_neon_(
        query_codes, query_scales, query_stride, query_scales_stride, depth, row_tokens, row_heads, group_rows,
        key_exponent, key_base, scale2, band, position_offset, position_count, query_row_codes, query_row_scales,
        rebased_scale2, rebased_scores, rebased, NUMKONG_NULL, output_rows, running_max2, running_sum, key_begins,
        key_ends, &group_key_begin, &group_key_end);
    for (nk_size_t tile_start = group_key_begin; tile_start < group_key_end; tile_start += tile_capacity) {
        nk_size_t const tile_length = nk_min_of_two(tile_capacity, group_key_end - tile_start);
        nk_byte_t const *keys_rows = keys_plane + tile_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + tile_start * row_bytes;
        // Each key and value tile widens once, then serves every query row of the group
        if (group_rebased)
            nk_attention_widen_rows_mxfp8e5m2_neon_(keys_rows, row_bytes, tile_length, depth, key_base, keys_tile);
        if (value_exponent != nk_attention_raw_plane_k)
            nk_attention_widen_rows_mxfp8e5m2_neon_(values_rows, row_bytes, tile_length, depth, value_base,
                                                    values_tile);
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_tile_mxfp8e5m2_neon_(
                rebased[group_row], query_row_codes[group_row], query_row_scales[group_row], rebased_scores[group_row],
                rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile, values_tile, tile_start,
                tile_length, key_begins[group_row], key_ends[group_row], key_exponent, value_exponent, depth, row_bytes,
                scores, output_rows[group_row], &running_max2[group_row], &running_sum[group_row]);
    }
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        nk_attention_store_row_scaled_neon_(output + token * output_stride_floats + head_idx * depth,
                                            output_rows[group_row], depth,
                                            running_sum[group_row] > 0 ? 1 / running_sum[group_row] : 0, value_base);
        if (log_sum_exp)
            log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2[group_row],
                                                                                          running_sum[group_row]);
    }
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const row_bytes = (depth) + depth / 32;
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

    for (nk_size_t key_value_head_idx = 0; key_value_head_idx < key_value_head_count && tasks_begin < tasks_end;
         key_value_head_idx++) {
        nk_size_t const head_first = key_value_head_idx * head_group_size, head_end = head_first + head_group_size;
        // Tokens any head of the group attends: its last head starts them, its first head ends them
        nk_size_t const token_first = (tasks_begin + head_count - head_end) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_first) / head_count;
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
            nk_size_t row_tokens[nk_attention_mx_rows_neon_k], row_heads[nk_attention_mx_rows_neon_k], group_rows;
            for (nk_size_t cursor = row_begin * head_group_size;
                 (group_rows = nk_attention_group_tasks_neon_(
                      query_first, head_first, head_group_size, head_count, tasks_begin, tasks_end,
                      row_end * head_group_size, nk_attention_mx_rows_neon_k, &cursor, row_tokens, row_heads)) != 0;)
                nk_attention_group_mxfp8e5m2_neon_(query_codes, query_scales, query_stride, query_scales_stride,
                                                   head_count, depth, row_tokens, row_heads, group_rows, keys_plane,
                                                   values_plane, row_bytes, key_exponent, value_exponent, scale2, band,
                                                   first_position - (nk_i64_t)query_first, position_count, output,
                                                   output_stride_floats, log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_neon(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neon_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_neon_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp8e5m2_neon_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_f32_neon(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                   nk_f32_t *y, nk_size_t rows, nk_size_t head_count, nk_size_t depth,
                                                   nk_size_t x_stride, nk_size_t y_stride, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t row_idx = 0; row_idx != rows; ++row_idx) {
        nk_f32_t const *cos_row = cos + row_idx * half_depth;
        nk_f32_t const *sin_row = sin + row_idx * half_depth;
        nk_f32_t const *x_row = (nk_f32_t const *)nk_advance_bytes_const_(x, row_idx * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)nk_advance_bytes_(y, row_idx * y_stride);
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t row_idx = 0; row_idx != rows; ++row_idx) {
        nk_f32_t const *cos_row = cos + row_idx * half_depth;
        nk_f32_t const *sin_row = sin + row_idx * half_depth;
        nk_bf16_t const *x_row = (nk_bf16_t const *)nk_advance_bytes_const_(x, row_idx * x_stride);
        nk_bf16_t *y_row = (nk_bf16_t *)nk_advance_bytes_(y, row_idx * y_stride);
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
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t row_idx = 0; row_idx != rows; ++row_idx) {
        nk_f32_t const *cos_row = cos + row_idx * half_depth;
        nk_f32_t const *sin_row = sin + row_idx * half_depth;
        nk_e4m3_t const *x_row = (nk_e4m3_t const *)nk_advance_bytes_const_(x, row_idx * x_stride);
        nk_e4m3_t *y_row = (nk_e4m3_t *)nk_advance_bytes_(y, row_idx * y_stride);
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
