/**
 *  @file include/numkong/attention/neonfhm.h
 *  @author Ash Vardanian
 *  @date July 8, 2026
 *  @brief Arm NEON ragged attention for F16, E4M3 and NVFP4, using @c FMLAL over F16 planes.
 *
 *  @sa c/numkong/attention.h
 *
 *  Mirrors the @c v128relaxed panel-flash shape with the family-shared packed header, segment
 *  directory, base-2 streaming softmax, and [tasks_begin, tasks_end) windows. F16 planes keep the
 *  source encoding, and every E4M3 value converts exactly to F16 at the pack boundary, the Skylake
 *  precedent. NVFP4 planes hold each element times its UE4M3 block scale, which F16 keeps exactly:
 *  E2M1 and UE4M3 carry six significant bits between them, from 2⁻¹⁰ up to 2688. So the hot loops
 *  run pure half-precision: scores keep four KV rows in flight through widening @c FMLAL and
 *  @c FMLAL2 pairs into F32 accumulators, and the weighted V accumulation shares the F16
 *  weight-broadcast path. The NVFP4 tensor scales fold into the score multiplier and into the
 *  normalization of every output row.
 */
#ifndef NUMKONG_ATTENTION_NEONFHM_H
#define NUMKONG_ATTENTION_NEONFHM_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONFHM_

#include <arm_neon.h> // `float16x8_t`

#include "numkong/types.h"            // `nk_u16_t`
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`, `nk_attention_pack_directory_`
#include "numkong/attention/neon.h"   // `nk_attention_softmax_panel_neon_`, `nk_attention_e4m3_row_to_f16_neon_`
#include "numkong/each/neon.h"        // `nk_exp2_f32x4_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+fp16+fp16fml"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+fp16+fp16fml")
#endif

enum {

    /** KV panel width in positions; the F32 score row (2 KB) stays L1-resident. */
    nk_attention_panel_neonfhm_k = 512,

    /** Deepest head this backend handles in scratch; deeper heads route to the serial kernel. */
    nk_attention_max_depth_neonfhm_k = 256,
};

/** Scores of one panel of F16 keys against the F16 query, four KV rows in flight through widening
 *  @c FMLAL and @c FMLAL2 pairs into F32. */
NUMKONG_INLINE void nk_attention_scores_panel_f16_neonfhm_(nk_u16_t const *query_row, nk_f32_t *scores,
                                                           nk_byte_t const *keys_rows, nk_size_t panel_length,
                                                           nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        nk_u16_t const *keys_row0 = (nk_u16_t const *)(keys_rows + (position_idx + 0) * plane_row_bytes);
        nk_u16_t const *keys_row1 = (nk_u16_t const *)(keys_rows + (position_idx + 1) * plane_row_bytes);
        nk_u16_t const *keys_row2 = (nk_u16_t const *)(keys_rows + (position_idx + 2) * plane_row_bytes);
        nk_u16_t const *keys_row3 = (nk_u16_t const *)(keys_rows + (position_idx + 3) * plane_row_bytes);
        float32x4_t sum0_f32x4 = vdupq_n_f32(0.0f), sum1_f32x4 = vdupq_n_f32(0.0f);
        float32x4_t sum2_f32x4 = vdupq_n_f32(0.0f), sum3_f32x4 = vdupq_n_f32(0.0f);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            float16x8_t const query_f16x8 = vreinterpretq_f16_u16(vld1q_u16(query_row + channel_idx));
            float16x8_t const keys0_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row0 + channel_idx));
            float16x8_t const keys1_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row1 + channel_idx));
            float16x8_t const keys2_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row2 + channel_idx));
            float16x8_t const keys3_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row3 + channel_idx));
            sum0_f32x4 = vfmlalq_low_f16(sum0_f32x4, query_f16x8, keys0_f16x8);
            sum0_f32x4 = vfmlalq_high_f16(sum0_f32x4, query_f16x8, keys0_f16x8);
            sum1_f32x4 = vfmlalq_low_f16(sum1_f32x4, query_f16x8, keys1_f16x8);
            sum1_f32x4 = vfmlalq_high_f16(sum1_f32x4, query_f16x8, keys1_f16x8);
            sum2_f32x4 = vfmlalq_low_f16(sum2_f32x4, query_f16x8, keys2_f16x8);
            sum2_f32x4 = vfmlalq_high_f16(sum2_f32x4, query_f16x8, keys2_f16x8);
            sum3_f32x4 = vfmlalq_low_f16(sum3_f32x4, query_f16x8, keys3_f16x8);
            sum3_f32x4 = vfmlalq_high_f16(sum3_f32x4, query_f16x8, keys3_f16x8);
        }
        vst1q_f32(scores + position_idx,
                  vpaddq_f32(vpaddq_f32(sum0_f32x4, sum1_f32x4), vpaddq_f32(sum2_f32x4, sum3_f32x4)));
    }
    for (; position_idx < panel_length; position_idx++) {
        nk_u16_t const *keys_row = (nk_u16_t const *)(keys_rows + position_idx * plane_row_bytes);
        float32x4_t sum_f32x4 = vdupq_n_f32(0.0f);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            float16x8_t const query_f16x8 = vreinterpretq_f16_u16(vld1q_u16(query_row + channel_idx));
            float16x8_t const keys_f16x8 = vreinterpretq_f16_u16(vld1q_u16(keys_row + channel_idx));
            sum_f32x4 = vfmlalq_low_f16(sum_f32x4, query_f16x8, keys_f16x8);
            sum_f32x4 = vfmlalq_high_f16(sum_f32x4, query_f16x8, keys_f16x8);
        }
        scores[position_idx] = vaddvq_f32(sum_f32x4);
    }
}

/** Adds the panel's weights, rounded to F16, times its F16 value rows into @p output_row through @c
 *  FMLAL and @c FMLAL2. */
NUMKONG_INLINE void nk_attention_weighted_sum_f16_neonfhm_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                           nk_byte_t const *values_rows, nk_size_t panel_length,
                                                           nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        float16x4_t const weight_f16x4 = vcvt_f16_f32(vdupq_n_f32(weights[position_idx]));
        float16x8_t const weight_f16x8 = vcombine_f16(weight_f16x4, weight_f16x4);
        nk_u16_t const *values_row = (nk_u16_t const *)(values_rows + position_idx * plane_row_bytes);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            float16x8_t const values_f16x8 = vreinterpretq_f16_u16(vld1q_u16(values_row + channel_idx));
            vst1q_f32(output_row + channel_idx,
                      vfmlalq_low_f16(vld1q_f32(output_row + channel_idx), values_f16x8, weight_f16x8));
            vst1q_f32(output_row + channel_idx + 4,
                      vfmlalq_high_f16(vld1q_f32(output_row + channel_idx + 4), values_f16x8, weight_f16x8));
        }
    }
}

/** Adds the panel's weights, rounded to F16, times its F16 value rows, @p depth apart, into
 *  @p output_row through @c FMLAL by element, four positions per pass in position order, so each
 *  output loads and stores once per pass. */
NUMKONG_INLINE void nk_attention_weighted_sum_tile_f16_neonfhm_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                                nk_u16_t const *values_rows, nk_size_t panel_length,
                                                                nk_size_t depth) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        float16x4_t const weights_f16x4 = vcvt_f16_f32(vld1q_f32(weights + position_idx));
        float16x8_t const weights_f16x8 = vcombine_f16(weights_f16x4, weights_f16x4);
        nk_u16_t const *values_row0 = values_rows + (position_idx + 0) * depth;
        nk_u16_t const *values_row1 = values_rows + (position_idx + 1) * depth;
        nk_u16_t const *values_row2 = values_rows + (position_idx + 2) * depth;
        nk_u16_t const *values_row3 = values_rows + (position_idx + 3) * depth;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx += 8) {
            float32x4_t low_f32x4 = vld1q_f32(output_row + channel_idx);
            float32x4_t high_f32x4 = vld1q_f32(output_row + channel_idx + 4);
            float16x8_t const values0_f16x8 = vreinterpretq_f16_u16(vld1q_u16(values_row0 + channel_idx));
            float16x8_t const values1_f16x8 = vreinterpretq_f16_u16(vld1q_u16(values_row1 + channel_idx));
            float16x8_t const values2_f16x8 = vreinterpretq_f16_u16(vld1q_u16(values_row2 + channel_idx));
            float16x8_t const values3_f16x8 = vreinterpretq_f16_u16(vld1q_u16(values_row3 + channel_idx));
            low_f32x4 = vfmlalq_laneq_low_f16(low_f32x4, values0_f16x8, weights_f16x8, 0);
            high_f32x4 = vfmlalq_laneq_high_f16(high_f32x4, values0_f16x8, weights_f16x8, 0);
            low_f32x4 = vfmlalq_laneq_low_f16(low_f32x4, values1_f16x8, weights_f16x8, 1);
            high_f32x4 = vfmlalq_laneq_high_f16(high_f32x4, values1_f16x8, weights_f16x8, 1);
            low_f32x4 = vfmlalq_laneq_low_f16(low_f32x4, values2_f16x8, weights_f16x8, 2);
            high_f32x4 = vfmlalq_laneq_high_f16(high_f32x4, values2_f16x8, weights_f16x8, 2);
            low_f32x4 = vfmlalq_laneq_low_f16(low_f32x4, values3_f16x8, weights_f16x8, 3);
            high_f32x4 = vfmlalq_laneq_high_f16(high_f32x4, values3_f16x8, weights_f16x8, 3);
            vst1q_f32(output_row + channel_idx, low_f32x4);
            vst1q_f32(output_row + channel_idx + 4, high_f32x4);
        }
    }
    nk_attention_weighted_sum_f16_neonfhm_(output_row, weights + position_idx,
                                           (nk_byte_t const *)(values_rows + position_idx * depth),
                                           panel_length - position_idx, depth, depth * sizeof(nk_f16_t));
}

/** Decodes an NVFP4 row of @p depth elements, a multiple of 16 up to 256, times their UE4M3 block
 *  scales into F16 @p destination, exactly: codes, scales and their products are normal F16. */
NUMKONG_INLINE void nk_attention_nvfp4_row_to_f16_neonfhm_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                           nk_u16_t *destination, nk_size_t depth) {
    nk_align_(16) nk_f32_t block_scales[16];
    nk_attention_ue4m3_row_to_f32_neon_(scales, depth, block_scales);
    for (nk_size_t block = 0; block * 16 < depth; block++) {
        float16x8x2_t const values_f16x8x2 = nk_attention_e2m1x16_to_f16x8x2_neon_(codes + block * 8);
        float16x8_t const scale_f16x8 = vdupq_n_f16((float16_t)block_scales[block]);
        vst1q_u16(destination + block * 16, vreinterpretq_u16_f16(vmulq_f16(values_f16x8x2.val[0], scale_f16x8)));
        vst1q_u16(destination + block * 16 + 8, vreinterpretq_u16_f16(vmulq_f16(values_f16x8x2.val[1], scale_f16x8)));
    }
}

/** Prepares the @p group_rows NVFP4 query rows of @p row_tokens and @p row_heads: each decoded to
 *  F16, its output zeroed, its softmax state reset and its band of keys found, each token's @p band
 *  position @p position_offset past its index. Returns the first key any of them sees; their last
 *  is @p key_ends at the last row, as the band only moves forward. */
NUMKONG_INLINE nk_size_t nk_attention_nvfp4_group_rows_neonfhm_(
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, nk_size_t query_scales_stride, nk_size_t depth,
    nk_size_t const *row_tokens, nk_size_t const *row_heads, nk_size_t group_rows, nk_diagonal_band_t band,
    nk_i64_t position_offset, nk_size_t position_count, nk_u16_t (*query_rows)[nk_attention_max_depth_neonfhm_k],
    nk_f32_t (*output_rows)[nk_attention_max_depth_neonfhm_k], nk_f32_t *running_max2, nk_f32_t *running_sum,
    nk_size_t *key_begins, nk_size_t *key_ends) {
    nk_size_t group_key_begin = position_count;
    for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
        nk_size_t const token = row_tokens[group_row], head_idx = row_heads[group_row];
        nk_attention_nvfp4_row_to_f16_neonfhm_(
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

/** Decodes an NVFP4 row of @p depth elements, a multiple of 16, through
 *  @c nk_attention_nvfp4_row_to_f16_neonfhm_ 256 elements at a time, at every depth. */
NUMKONG_INLINE void nk_attention_backward_widen_nvfp4_neonfhm_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                               nk_size_t depth, nk_u16_t *destination) {
    for (nk_size_t first = 0; first < depth; first += 256)
        nk_attention_nvfp4_row_to_f16_neonfhm_(codes + first / 2, scales + first / 16, destination + first,
                                               depth - first < 256 ? depth - first : 256);
}

/** @c nk_attention_backward_stage_nvfp4_neon_ into F16 @p query_halves through
 *  @c nk_attention_backward_widen_nvfp4_neonfhm_. */
NUMKONG_INLINE void nk_attention_backward_stage_nvfp4_neonfhm_(nk_nvfp4_cref_t const *queries, nk_size_t query_stride,
                                                               nk_size_t depth, nk_size_t first_token,
                                                               nk_size_t first_head, nk_size_t row_count,
                                                               nk_size_t block_first, nk_size_t grid_rows,
                                                               nk_u16_t *query_halves) {
    nk_size_t const query_scales_stride = query_stride / 8;
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_attention_backward_widen_nvfp4_neonfhm_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * depth / 2,
            (nk_u8_t const *)queries->scales + token * query_scales_stride + head_index * depth / 16, depth,
            query_halves + row * depth);
    }
}

/** @c nk_attention_backward_bytes_f32_neon_ plus a panel's F16 keys and a block's F16 Q rows. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_nvfp4_neonfhm_(nk_size_t depth) {
    return nk_attention_backward_bytes_f32_neon_(depth) +
           (nk_attention_panel_neon_k + nk_attention_backward_rows_neon_k) * depth * sizeof(nk_f16_t);
}

/** @c nk_attention_backward_tile_f32x4x4_neon_ over NVFP4 rows of @p depth, a multiple of 16, whose
 *  Sᵀ takes each live row's F16 Q at @p query_halves against the tile's F16 keys at @p key_halves
 *  through @c FMLAL, while dPᵀ, P, dS, dV and dK stay F32. */
NUMKONG_INLINE void nk_attention_backward_tile_nvfp4_neonfhm_(
    nk_u16_t const *key_halves, nk_u16_t const *query_halves, nk_f32_t const *values, nk_size_t tile_first,
    nk_size_t tile_live, nk_size_t key_first, nk_size_t depth, nk_size_t live_rows,
    nk_f32_t const *gradients_transposed, nk_f32_t const *query_rows, nk_f32_t const *gradient_rows,
    nk_f32_t const *log_sum_exp2, nk_f32_t const *row_dots, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    nk_f32_t scale, nk_f32_t const *row_scale2, nk_f32_t const *query_high, nk_f32_t const *query_low,
    nk_f32_t const *const *output_rows, nk_f32_t *weights, nk_f32_t *score_gradients, nk_f32_t *key_gradient_rows,
    nk_f32_t *value_gradient_rows, nk_size_t gradient_stride_floats, int finite_rows) {
    nk_size_t const rows = nk_attention_backward_rows_neon_k;
    nk_align_(16) nk_f32_t row_scores[nk_attention_backward_rows_neon_k][4] = {{0}};
    for (nk_size_t row = 0; row < live_rows; row++)
        nk_attention_scores_panel_f16_neonfhm_(query_halves + row * depth, row_scores[row],
                                               (nk_byte_t const *)(key_halves + (tile_first - key_first) * depth),
                                               tile_live, depth, depth * sizeof(nk_f16_t));
    nk_f32_t const *value_rows[4];
    for (nk_size_t key = 0; key < 4; key++)
        value_rows[key] = values + (tile_first - key_first + (key < tile_live ? key : tile_live - 1)) * depth;
    for (nk_size_t half = 0; half < rows; half += 8) {
        float32x4_t scores_f32x4[4][2], products_f32x4[4][2];
        for (nk_size_t part = 0; part < 2; part++) {
            uint32x4_t scores_u32x4[4];
            for (nk_size_t row = 0; row < 4; row++)
                scores_u32x4[row] = vld1q_u32((nk_u32_t const *)row_scores[half + part * 4 + row]);
            nk_dots_transpose_b32x4x4_neon_(scores_u32x4);
            for (nk_size_t key = 0; key < 4; key++)
                scores_f32x4[key][part] = vreinterpretq_f32_u32(scores_u32x4[key]),
                products_f32x4[key][part] = vdupq_n_f32(0);
        }
        nk_f32_t const *gradients = gradients_transposed + half;
        for (nk_size_t channel = 0; channel < depth; channel++) {
            float32x4_t const gradient0_f32x4 = vld1q_f32(gradients + channel * rows),
                              gradient1_f32x4 = vld1q_f32(gradients + channel * rows + 4);
            for (nk_size_t key = 0; key < 4; key++)
                products_f32x4[key][0] = vfmaq_n_f32(products_f32x4[key][0], gradient0_f32x4, value_rows[key][channel]),
                products_f32x4[key][1] = vfmaq_n_f32(products_f32x4[key][1], gradient1_f32x4, value_rows[key][channel]);
        }
        for (nk_size_t key = 0; key < 4; key++)
            for (nk_size_t part = 0; part < 2; part++) {
                float32x4_t const shift_f32x4 = vld1q_f32(row_scale2 + rows + half + part * 4);
                scores_f32x4[key][part] = vmulq_f32(vmulq_f32(scores_f32x4[key][part], shift_f32x4), shift_f32x4);
            }
        for (nk_size_t quad = 0; quad < 8; quad++) {
            nk_size_t const key = quad / 2, part = quad % 2, row = half + part * 4;
            // A dead key's dS lands on its own weights, which nothing past this tile reads
            nk_f32_t *key_score_gradients = key < tile_live ? score_gradients + (tile_first - key_first + key) * rows
                                                            : weights + key * rows;
            float32x4_t weight_f32x4, score_gradient_f32x4;
            nk_attention_backward_weights_f32x4_neon_(
                scores_f32x4[key][part], products_f32x4[key][part], tile_first + key, log_sum_exp2 + row,
                row_dots + row, visible_begin + row, visible_end + row, scale, vld1q_f32(row_scale2 + row),
                &weight_f32x4, &score_gradient_f32x4);
            score_gradient_f32x4 = nk_attention_backward_recenter_f32x4_neon_(
                score_gradient_f32x4, weight_f32x4, gradient_rows + row * depth, depth, value_rows[key],
                output_rows + row, depth, scale, 1, 1);
            vst1q_f32(weights + key * rows + row, weight_f32x4);
            vst1q_f32(key_score_gradients + row, score_gradient_f32x4);
        }
    }
    nk_attention_backward_tile_gradients_f32x4x4_neon_(tile_first, tile_live, key_first, depth, live_rows, query_rows,
                                                       gradient_rows, visible_begin, visible_end, query_high, query_low,
                                                       weights, score_gradients, key_gradient_rows, value_gradient_rows,
                                                       gradient_stride_floats, finite_rows);
}

/** @c nk_attention_backward_block_f32_neon_ for NVFP4 with Sᵀ through
 *  @c nk_attention_backward_tile_nvfp4_neonfhm_, over a panel's keys in F32 at @p keys and in F16
 *  at @p key_halves, once the caller staged the block's F32 Q rows and F16 @p query_halves. */
NUMKONG_INLINE void nk_attention_backward_block_nvfp4_neonfhm_(
    void const *key_value_packed, nk_u16_t const *key_halves, nk_u16_t const *query_halves, nk_f32_t const *keys,
    nk_f32_t const *values, int finite_keys, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t output_stride,
    nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_f32_t score_scale,
    nk_i32_t score_exponent, nk_diagonal_band_t band, nk_size_t task_index, nk_size_t key_begin, nk_size_t key_end,
    nk_size_t block_first, nk_f32_t *scratch) {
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
    nk_size_t const rows = nk_attention_backward_rows_neon_k;
    nk_f32_t *gradients_transposed = scratch + depth * rows;
    nk_f32_t *query_rows = gradients_transposed + depth * rows, *gradient_rows = query_rows + rows * depth;
    nk_f32_t *weights = gradient_rows + rows * depth;
    nk_f32_t *score_gradients = weights + nk_attention_backward_keys_neon_k * rows;
    nk_f32_t *log_sum_exp2 = score_gradients + nk_attention_panel_neon_k * rows;
    nk_f32_t *row_dots = log_sum_exp2 + rows;
    nk_i32_t *visible_begin = (nk_i32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_f32_t const *row_scale2 = (nk_f32_t const *)(visible_end + rows);
    nk_size_t const grid_rows = head_group_size * row_count;
    nk_size_t const live_rows = grid_rows - block_first < rows ? grid_rows - block_first : rows;
    nk_size_t range_begin, range_end;
    nk_f32_t *query_gradient_rows[nk_attention_backward_rows_neon_k];
    nk_f32_t const *output_rows[nk_attention_backward_rows_neon_k];
    nk_f32_t query_high[nk_attention_backward_rows_neon_k], query_low[nk_attention_backward_rows_neon_k];
    nk_attention_backward_rows_f32_neon_(
        output, output_gradient, log_sum_exp, query_gradient, head_count, depth, output_stride, query_gradient_stride,
        query_offsets[segment_index], key_value_head_index * head_group_size, row_count, first_position, position_count,
        band, block_first, live_rows, key_begin, key_end, score_scale, score_exponent, NUMKONG_NULL, scratch,
        query_gradient_rows, output_rows, query_high, query_low, &range_begin, &range_end);
    if (range_begin >= range_end) return;
    int const finite_rows = nk_attention_backward_finite_f32_neon_(query_rows, 2 * rows * depth);
    for (nk_size_t tile_first = range_begin; tile_first < range_end; tile_first += nk_attention_backward_keys_neon_k) {
        nk_size_t const tile_live = range_end - tile_first < nk_attention_backward_keys_neon_k
                                        ? range_end - tile_first
                                        : nk_attention_backward_keys_neon_k;
        nk_attention_backward_tile_nvfp4_neonfhm_(
            key_halves, query_halves, values, tile_first, tile_live, key_begin, depth, live_rows, gradients_transposed,
            query_rows, gradient_rows, log_sum_exp2, row_dots, visible_begin, visible_end, scale, row_scale2,
            query_high, query_low, output_rows, weights, score_gradients, key_gradient + first_gradient,
            value_gradient + first_gradient, gradient_stride_floats, finite_rows);
    }
    for (nk_size_t row = 0; row < live_rows; row += 4) {
        nk_f32_t *const four_rows[4] = {query_gradient_rows[row], query_gradient_rows[row + 1],
                                        query_gradient_rows[row + 2], query_gradient_rows[row + 3]};
        nk_attention_backward_queries_f32x4x4_neon_(keys, depth, key_begin, range_begin, range_end, depth,
                                                    score_gradients, visible_begin, visible_end, finite_keys, row,
                                                    four_rows);
    }
}

/**
 *  @brief NVFP4 attention backward with @c FMLAL scores in @c nk_attention_backward_nvfp4_neon_'s
 *      order, over the workspace of @c nk_attention_backward_bytes_nvfp4_neonfhm_, at every depth.
 *
 *  Each panel's keys also decode exactly to F16 after the F32 panel, and each block's Q rows after
 *  their F32 rows, for @c nk_attention_backward_block_nvfp4_neonfhm_.
 */
NUMKONG_INLINE void nk_attention_backward_nvfp4_neonfhm_(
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
    nk_u16_t *key_halves = (nk_u16_t *)nk_advance_bytes_(rows, nk_attention_backward_bytes_f32_neon_(depth));
    nk_u16_t *query_halves = key_halves + nk_attention_panel_neon_k * depth;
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
                nk_attention_backward_widen_nvfp4_neonfhm_(key_row, key_row + depth / 2, depth,
                                                           key_halves + (position - key_begin) * depth);
                nk_attention_widen_nvfp4_neon_(value_row, value_row + depth / 2, depth, header->value_tensor_scale,
                                               values + (position - key_begin) * depth);
            }
            int const finite_keys = nk_attention_backward_finite_f32_neon_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_nvfp4_neon_(queries, query_stride, depth, first_token,
                                                        key_value_head_index * head_group_size, row_count, block_first,
                                                        grid_rows, query_rows);
                nk_attention_backward_stage_nvfp4_neonfhm_(queries, query_stride, depth, first_token,
                                                           key_value_head_index * head_group_size, row_count,
                                                           block_first, grid_rows, query_halves);
                nk_attention_backward_block_nvfp4_neonfhm_(
                    key_value_packed, key_halves, query_halves, keys, values, finite_keys, output, output_gradient,
                    log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets,
                    output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                    scale * NUMKONG_F32_LOG2E_ * factor.mantissa, factor.exponent, band, task_index, key_begin, key_end,
                    block_first, scratch);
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

#if NUMKONG_TARGET_NEONFHM
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_f16_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Planes keep the raw F16 encoding, past the NEON depths in serial F32
    bytes = depth > nk_attention_max_depth_neonfhm_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_f16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_neonfhm(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_f16_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                      nk_size_t segment_count, nk_f16_t const *keys,
                                                      nk_size_t key_stride, nk_f16_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonfhm_k) {
        nk_attention_pack_f16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                      segment_count, key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                      nk_cap_neonfhm_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, padded_row_bytes, nk_cap_neonfhm_k);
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
                                   key_value_head_idx * depth * sizeof(nk_f16_t);
            char const *values_row = (char const *)values + (position_first + position_idx) * value_stride +
                                     key_value_head_idx * depth * sizeof(nk_f16_t);
            nk_attention_copy_row_b16_neon_(keys_row, (nk_u16_t *)(keys_plane + position_idx * padded_row_bytes), depth,
                                            depth_padded);
            nk_attention_copy_row_b16_neon_(values_row, (nk_u16_t *)(values_plane + position_idx * padded_row_bytes),
                                            depth, depth_padded);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_f16_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_f16_t const *keys, nk_size_t key_stride,
                                                        nk_f16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonfhm_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonfhm_k)
        nk_attention_append_f16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                        tasks_begin, tasks_end);
    else
        nk_attention_append_f16_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_neonfhm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_f16_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neonfhm_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonfhm_k) {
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
    nk_size_t const panel_width = nk_attention_panel_neonfhm_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t query_row[nk_attention_max_depth_neonfhm_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neonfhm_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neonfhm_k];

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
                nk_attention_copy_row_b16_neon_((nk_byte_t const *)queries + (query_first + row_idx) * query_stride +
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
                    nk_attention_scores_panel_f16_neonfhm_(query_row, scores,
                                                           keys_plane + panel_start * plane_row_bytes, panel_length,
                                                           depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, panel_length, scale2,
                                                                                 &running_max2, &running_sum);
                    nk_attention_scale_row_neon_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_f16_neonfhm_(output_row, scores,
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

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Planes store the exact F16 widening of the E4M3 inputs, past the NEON depths in serial F32
    bytes = depth > nk_attention_max_depth_neonfhm_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_f16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_neonfhm(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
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
    if (depth > nk_attention_max_depth_neonfhm_k) {
        nk_attention_pack_e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_neonfhm_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, padded_row_bytes, nk_cap_neonfhm_k);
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
                                   key_value_head_idx * depth;
            char const *values_row = (char const *)values + (position_first + position_idx) * value_stride +
                                     key_value_head_idx * depth;
            nk_attention_e4m3_row_to_f16_neon_(keys_row, (nk_u16_t *)(keys_plane + position_idx * padded_row_bytes),
                                               depth, depth_padded);
            nk_attention_e4m3_row_to_f16_neon_(values_row, (nk_u16_t *)(values_plane + position_idx * padded_row_bytes),
                                               depth, depth_padded);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_e4m3_t const *keys, nk_size_t key_stride,
                                                         nk_e4m3_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonfhm_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonfhm_k)
        nk_attention_append_e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_e4m3_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_neonfhm(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neonfhm_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonfhm_k) {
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
    nk_size_t const panel_width = nk_attention_panel_neonfhm_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t query_row[nk_attention_max_depth_neonfhm_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neonfhm_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neonfhm_k];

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
                nk_attention_e4m3_row_to_f16_neon_(
                    (nk_byte_t const *)queries + (query_first + row_idx) * query_stride + head_idx * depth, query_row,
                    depth, depth_padded);
                nk_attention_zero_row_neon_(output_row, depth_padded);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_f16_neonfhm_(query_row, scores,
                                                           keys_plane + panel_start * plane_row_bytes, panel_length,
                                                           depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, panel_length, scale2,
                                                                                 &running_max2, &running_sum);
                    nk_attention_scale_row_neon_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_f16_neonfhm_(output_row, scores,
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

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_NVFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as stored, codes then block scales, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth / 2 + depth / 16);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_neonfhm(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_neonfhm(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_nvfp4_cref_t const *keys, nk_size_t key_stride, nk_nvfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 16 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_nvfp4_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                  key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_neonfhm_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_nvfp4_neonfhm(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                          nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonfhm_k);
    if (validation != nk_success_k) return validation;
    nk_status_t const tensor_scales = nk_attention_append_tensor_scales_serial_(keys, values, key_value_packed);
    if (tensor_scales != nk_success_k) return tensor_scales;
    nk_attention_append_nvfp4_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                    tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_neonfhm(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

/** Attends the @p group_rows NVFP4 query rows of @p row_tokens and @p row_heads, whose heads
 *  share one cached key and value plane pair, each token at key position @p position_offset past
 *  its index: each 32-key tile widens to F16 once for every row, then it stores the outputs and
 *  log-sum-exps of every row. */
NUMKONG_INLINE void nk_attention_group_nvfp4_neonfhm_(
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, nk_size_t query_scales_stride, nk_size_t head_count,
    nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads, nk_size_t group_rows,
    nk_u8_t const *keys_plane, nk_u8_t const *values_plane, nk_size_t row_bytes, nk_f32_t scale2,
    nk_f32_t value_tensor_scale, nk_diagonal_band_t band, nk_i64_t position_offset, nk_size_t position_count,
    nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_nvfp4_tile_neon_k;
    nk_size_t const widened_row_bytes = depth * sizeof(nk_f16_t);
    nk_align_(64) nk_u16_t query_rows[nk_attention_nvfp4_rows_neon_k][nk_attention_max_depth_neonfhm_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_nvfp4_rows_neon_k][nk_attention_max_depth_neonfhm_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_nvfp4_tile_neon_k * nk_attention_max_depth_neonfhm_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_nvfp4_tile_neon_k * nk_attention_max_depth_neonfhm_k];
    nk_align_(64) nk_f32_t scores[nk_attention_nvfp4_tile_neon_k];
    nk_f32_t running_max2[nk_attention_nvfp4_rows_neon_k], running_sum[nk_attention_nvfp4_rows_neon_k];
    nk_size_t key_begins[nk_attention_nvfp4_rows_neon_k], key_ends[nk_attention_nvfp4_rows_neon_k];
    nk_size_t const group_key_begin = nk_attention_nvfp4_group_rows_neonfhm_(
        queries, query_stride, query_scales_stride, depth, row_tokens, row_heads, group_rows, band, position_offset,
        position_count, query_rows, output_rows, running_max2, running_sum, key_begins, key_ends);
    nk_size_t const group_key_end = key_ends[group_rows - 1];
    for (nk_size_t tile_start = group_key_begin; tile_start < group_key_end; tile_start += tile_capacity) {
        nk_size_t const tile_length = nk_min_of_two(tile_capacity, group_key_end - tile_start);
        // Each key and value row widens to F16 once, then serves every query row of the group
        for (nk_size_t position_idx = 0; position_idx < tile_length; position_idx++) {
            nk_u8_t const *key_row = keys_plane + (tile_start + position_idx) * row_bytes;
            nk_u8_t const *value_row = values_plane + (tile_start + position_idx) * row_bytes;
            nk_attention_nvfp4_row_to_f16_neonfhm_(key_row, key_row + depth / 2, keys_tile + position_idx * depth,
                                                   depth);
            nk_attention_nvfp4_row_to_f16_neonfhm_(value_row, value_row + depth / 2, values_tile + position_idx * depth,
                                                   depth);
        }
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++) {
            nk_size_t const first = nk_max_of_two(tile_start, key_begins[group_row]);
            nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_ends[group_row]);
            if (first >= last) continue;
            nk_attention_scores_panel_f16_neonfhm_(query_rows[group_row], scores,
                                                   (nk_byte_t const *)(keys_tile + (first - tile_start) * depth),
                                                   last - first, depth, widened_row_bytes);
            nk_f32_t const correction = nk_attention_softmax_panel_neon_(
                scores, last - first, scale2, &running_max2[group_row], &running_sum[group_row]);
            nk_attention_scale_row_neon_(output_rows[group_row], depth, correction);
            nk_attention_weighted_sum_tile_f16_neonfhm_(
                output_rows[group_row], scores, values_tile + (first - tile_start) * depth, last - first, depth);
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

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_neonfhm_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonfhm_k) {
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
                nk_attention_group_nvfp4_neonfhm_(
                    queries, query_stride, query_scales_stride, head_count, depth, row_tokens, row_heads, group_rows,
                    keys_plane, values_plane, row_bytes, scale2, header->value_tensor_scale, band,
                    first_position - (nk_i64_t)query_first, position_count, output, output_stride_floats, log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_neonfhm(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_nvfp4_neonfhm_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_neonfhm(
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
        key_value_packed, nk_cap_neonfhm_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_nvfp4_neonfhm_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_nvfp4_neonfhm_(queries, key_value_packed, output, output_gradient, log_sum_exp,
                                         query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets,
                                         query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
                                         scale, band, tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_NEONFHM

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_NEONFHM_
#endif // NUMKONG_ARCH_ARM64_

#endif // NUMKONG_ATTENTION_NEONFHM_H
