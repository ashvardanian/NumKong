/**
 *  @file include/numkong/attention/neonbfdot.h
 *  @author Ash Vardanian
 *  @date July 8, 2026
 *  @brief Arm NEON ragged attention backend for BF16 and the MX formats, using @c BFDOT.
 *
 *  @sa c/numkong/attention.h
 *
 *  Mirrors the @c v128relaxed panel-flash shape with the family-shared packed header, segment
 *  directory, base-2 streaming softmax, and [tasks_begin, tasks_end) windows. Scores run four KV
 *  rows in flight through @c BFDOT, so one query-vector load feeds four dot steps. The softmax
 *  stays in F32, and the V accumulation widens BF16 rows with one @c SHLL pair per eight channels.
 *  K/V planes keep the raw BF16 encoding, with channels zero-padded to eight for the dot lanes.
 *
 *  MX planes are the serial rebased planes held in BF16, which keeps every rebased element exactly,
 *  with the plane-exponent table at their own bound. Each query row rebases into BF16 scratch by
 *  its own largest block exponent when its blocks fit the window, and its scores take 2 to the sum
 *  of both bases in the multiplier. Raw key planes and query rows past the window score through the
 *  serial helpers instead, and raw value planes decode through them.
 */
#ifndef NUMKONG_ATTENTION_NEONBFDOT_H
#define NUMKONG_ATTENTION_NEONBFDOT_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_NEONBFDOT_

#include <arm_neon.h> // `bfloat16x8_t`

#include "numkong/types.h"            // `nk_i8_t`
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`, `nk_attention_pack_directory_`
#include "numkong/attention/neon.h"   // `nk_attention_pack_mxfp4_neon_`, `nk_attention_softmax_panel_neon_`
#include "numkong/each/neon.h"        // `nk_exp2_f32x4_neon_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("arch=armv8.2-a+simd+bf16"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+simd+bf16")
#endif

enum {

    /** KV panel width in positions; the F32 score row (2 KB) stays L1-resident. */
    nk_attention_panel_neonbfdot_k = 512,

    /** Deepest head this backend handles in scratch; deeper heads route to the serial kernel. */
    nk_attention_max_depth_neonbfdot_k = 256,
};

/** Scores of one panel of BF16 keys against the BF16 query, four KV rows in flight through
 *  @c BFMLALB and @c BFMLALT into F32. */
NUMKONG_INLINE void nk_attention_scores_panel_bf16_neonbfdot_(nk_u16_t const *query_row, nk_f32_t *scores,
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
            bfloat16x8_t const query_bf16x8 = vreinterpretq_bf16_u16(vld1q_u16(query_row + channel_idx));
            bfloat16x8_t const keys0_bf16x8 = vreinterpretq_bf16_u16(vld1q_u16(keys_row0 + channel_idx));
            bfloat16x8_t const keys1_bf16x8 = vreinterpretq_bf16_u16(vld1q_u16(keys_row1 + channel_idx));
            bfloat16x8_t const keys2_bf16x8 = vreinterpretq_bf16_u16(vld1q_u16(keys_row2 + channel_idx));
            bfloat16x8_t const keys3_bf16x8 = vreinterpretq_bf16_u16(vld1q_u16(keys_row3 + channel_idx));
            // Widening FMAs round each product like the F32 scorer; BFDOT does not
            sum0_f32x4 = vbfmlalbq_f32(sum0_f32x4, query_bf16x8, keys0_bf16x8);
            sum1_f32x4 = vbfmlalbq_f32(sum1_f32x4, query_bf16x8, keys1_bf16x8);
            sum2_f32x4 = vbfmlalbq_f32(sum2_f32x4, query_bf16x8, keys2_bf16x8);
            sum3_f32x4 = vbfmlalbq_f32(sum3_f32x4, query_bf16x8, keys3_bf16x8);
            sum0_f32x4 = vbfmlaltq_f32(sum0_f32x4, query_bf16x8, keys0_bf16x8);
            sum1_f32x4 = vbfmlaltq_f32(sum1_f32x4, query_bf16x8, keys1_bf16x8);
            sum2_f32x4 = vbfmlaltq_f32(sum2_f32x4, query_bf16x8, keys2_bf16x8);
            sum3_f32x4 = vbfmlaltq_f32(sum3_f32x4, query_bf16x8, keys3_bf16x8);
        }
        vst1q_f32(scores + position_idx,
                  vpaddq_f32(vpaddq_f32(sum0_f32x4, sum1_f32x4), vpaddq_f32(sum2_f32x4, sum3_f32x4)));
    }
    for (; position_idx < panel_length; position_idx++) {
        nk_u16_t const *keys_row = (nk_u16_t const *)(keys_rows + position_idx * plane_row_bytes);
        float32x4_t sum_f32x4 = vdupq_n_f32(0.0f);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            bfloat16x8_t const query_bf16x8 = vreinterpretq_bf16_u16(vld1q_u16(query_row + channel_idx));
            bfloat16x8_t const keys_bf16x8 = vreinterpretq_bf16_u16(vld1q_u16(keys_row + channel_idx));
            sum_f32x4 = vbfmlaltq_f32(vbfmlalbq_f32(sum_f32x4, query_bf16x8, keys_bf16x8), query_bf16x8, keys_bf16x8);
        }
        scores[position_idx] = vaddvq_f32(sum_f32x4);
    }
}

/** Adds the panel's weights, rounded to BF16, times its BF16 value rows, @p row_bytes apart, into
 *  @p output_row through @c BFMLALB and @c BFMLALT by element, eight positions per pass: each eight
 *  channels keep their even ones in the first four lanes and their odd ones in the last four, until
 *  @c nk_attention_interleave_row_neonbfdot_ restores them. */
NUMKONG_INLINE void nk_attention_weighted_sum_bf16_neonbfdot_(nk_f32_t *output_row, nk_f32_t const *weights,
                                                              nk_byte_t const *values_rows, nk_size_t panel_length,
                                                              nk_size_t depth_padded, nk_size_t row_bytes) {
    nk_size_t position_idx = 0;
    for (; position_idx + 8 <= panel_length; position_idx += 8) {
        bfloat16x8_t const weights_bf16x8 = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(weights + position_idx)),
                                                                vld1q_f32(weights + position_idx + 4));
        nk_byte_t const *values_row0 = values_rows + (position_idx + 0) * row_bytes;
        nk_byte_t const *values_row1 = values_rows + (position_idx + 1) * row_bytes;
        nk_byte_t const *values_row2 = values_rows + (position_idx + 2) * row_bytes;
        nk_byte_t const *values_row3 = values_rows + (position_idx + 3) * row_bytes;
        nk_byte_t const *values_row4 = values_rows + (position_idx + 4) * row_bytes;
        nk_byte_t const *values_row5 = values_rows + (position_idx + 5) * row_bytes;
        nk_byte_t const *values_row6 = values_rows + (position_idx + 6) * row_bytes;
        nk_byte_t const *values_row7 = values_rows + (position_idx + 7) * row_bytes;
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            nk_size_t const chunk_bytes = channel_idx * sizeof(nk_bf16_t);
            float32x4_t even_f32x4 = vld1q_f32(output_row + channel_idx);
            float32x4_t odd_f32x4 = vld1q_f32(output_row + channel_idx + 4);
            bfloat16x8_t const values0_bf16x8 = vld1q_bf16((bfloat16_t const *)(values_row0 + chunk_bytes));
            bfloat16x8_t const values1_bf16x8 = vld1q_bf16((bfloat16_t const *)(values_row1 + chunk_bytes));
            bfloat16x8_t const values2_bf16x8 = vld1q_bf16((bfloat16_t const *)(values_row2 + chunk_bytes));
            bfloat16x8_t const values3_bf16x8 = vld1q_bf16((bfloat16_t const *)(values_row3 + chunk_bytes));
            bfloat16x8_t const values4_bf16x8 = vld1q_bf16((bfloat16_t const *)(values_row4 + chunk_bytes));
            bfloat16x8_t const values5_bf16x8 = vld1q_bf16((bfloat16_t const *)(values_row5 + chunk_bytes));
            bfloat16x8_t const values6_bf16x8 = vld1q_bf16((bfloat16_t const *)(values_row6 + chunk_bytes));
            bfloat16x8_t const values7_bf16x8 = vld1q_bf16((bfloat16_t const *)(values_row7 + chunk_bytes));
            even_f32x4 = vbfmlalbq_laneq_f32(even_f32x4, values0_bf16x8, weights_bf16x8, 0);
            odd_f32x4 = vbfmlaltq_laneq_f32(odd_f32x4, values0_bf16x8, weights_bf16x8, 0);
            even_f32x4 = vbfmlalbq_laneq_f32(even_f32x4, values1_bf16x8, weights_bf16x8, 1);
            odd_f32x4 = vbfmlaltq_laneq_f32(odd_f32x4, values1_bf16x8, weights_bf16x8, 1);
            even_f32x4 = vbfmlalbq_laneq_f32(even_f32x4, values2_bf16x8, weights_bf16x8, 2);
            odd_f32x4 = vbfmlaltq_laneq_f32(odd_f32x4, values2_bf16x8, weights_bf16x8, 2);
            even_f32x4 = vbfmlalbq_laneq_f32(even_f32x4, values3_bf16x8, weights_bf16x8, 3);
            odd_f32x4 = vbfmlaltq_laneq_f32(odd_f32x4, values3_bf16x8, weights_bf16x8, 3);
            even_f32x4 = vbfmlalbq_laneq_f32(even_f32x4, values4_bf16x8, weights_bf16x8, 4);
            odd_f32x4 = vbfmlaltq_laneq_f32(odd_f32x4, values4_bf16x8, weights_bf16x8, 4);
            even_f32x4 = vbfmlalbq_laneq_f32(even_f32x4, values5_bf16x8, weights_bf16x8, 5);
            odd_f32x4 = vbfmlaltq_laneq_f32(odd_f32x4, values5_bf16x8, weights_bf16x8, 5);
            even_f32x4 = vbfmlalbq_laneq_f32(even_f32x4, values6_bf16x8, weights_bf16x8, 6);
            odd_f32x4 = vbfmlaltq_laneq_f32(odd_f32x4, values6_bf16x8, weights_bf16x8, 6);
            even_f32x4 = vbfmlalbq_laneq_f32(even_f32x4, values7_bf16x8, weights_bf16x8, 7);
            odd_f32x4 = vbfmlaltq_laneq_f32(odd_f32x4, values7_bf16x8, weights_bf16x8, 7);
            vst1q_f32(output_row + channel_idx, even_f32x4);
            vst1q_f32(output_row + channel_idx + 4, odd_f32x4);
        }
    }
    for (; position_idx < panel_length; position_idx++) {
        bfloat16x8_t const weight_bf16x8 = vcvtq_low_bf16_f32(vdupq_n_f32(weights[position_idx]));
        nk_byte_t const *values_row = values_rows + position_idx * row_bytes;
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            bfloat16x8_t const values_bf16x8 = vld1q_bf16(
                (bfloat16_t const *)(values_row + channel_idx * sizeof(nk_bf16_t)));
            vst1q_f32(output_row + channel_idx,
                      vbfmlalbq_laneq_f32(vld1q_f32(output_row + channel_idx), values_bf16x8, weight_bf16x8, 0));
            vst1q_f32(output_row + channel_idx + 4,
                      vbfmlaltq_laneq_f32(vld1q_f32(output_row + channel_idx + 4), values_bf16x8, weight_bf16x8, 0));
        }
    }
}

/** Restores channel order in @p output_row after @c nk_attention_weighted_sum_bf16_neonbfdot_. */
NUMKONG_INLINE void nk_attention_interleave_row_neonbfdot_(nk_f32_t *output_row, nk_size_t depth_padded) {
    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
        float32x4_t const even_f32x4 = vld1q_f32(output_row + channel_idx);
        float32x4_t const odd_f32x4 = vld1q_f32(output_row + channel_idx + 4);
        vst1q_f32(output_row + channel_idx, vzip1q_f32(even_f32x4, odd_f32x4));
        vst1q_f32(output_row + channel_idx + 4, vzip2q_f32(even_f32x4, odd_f32x4));
    }
}

/** Folds the keys @p key_begin up to @p key_end of a BF16 key and value plane pair, rows
 *  @p row_bytes apart, into @p output_row one panel of @p scores at a time: scores through
 *  @c BFMLAL, the online softmax over @p running_max2 and @p running_sum, and values through
 *  @c BFMLAL, which leaves each eight channels of the row in even-odd order. */
NUMKONG_INLINE void nk_attention_row_bf16_neonbfdot_(nk_u16_t const *query_row, nk_byte_t const *keys_plane,
                                                     nk_byte_t const *values_plane, nk_size_t key_begin,
                                                     nk_size_t key_end, nk_size_t depth_padded, nk_size_t row_bytes,
                                                     nk_f32_t scale2, nk_f32_t *scores, nk_f32_t *output_row,
                                                     nk_f32_t *running_max2, nk_f32_t *running_sum) {
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += nk_attention_panel_neonbfdot_k) {
        nk_size_t const panel_length = nk_min_of_two((nk_size_t)nk_attention_panel_neonbfdot_k, key_end - panel_start);
        nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, keys_plane + panel_start * row_bytes, panel_length,
                                                  depth_padded, row_bytes);
        nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, panel_length, scale2, running_max2,
                                                                     running_sum);
        nk_attention_scale_row_neon_(output_row, depth_padded, correction);
        nk_attention_weighted_sum_bf16_neonbfdot_(output_row, scores, values_plane + panel_start * row_bytes,
                                                  panel_length, depth_padded, row_bytes);
    }
}

/** Folds one widened tile of a cached MXFP4 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp4_neonbfdot_(
    nk_u16_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp4_neon_(query_row_codes, query_row_scales, scores, keys_rows + offset * row_bytes,
                                              key_exponent, length, depth, scale2, row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neonbfdot_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp4_neon_(output_row, scores, values_rows + offset * row_bytes, value_exponent,
                                                  length, depth, row_bytes);
}

/** Folds one widened tile of a cached MXFP6E2M3 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp6e2m3_neonbfdot_(
    nk_u16_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp6e2m3_neon_(query_row_codes, query_row_scales, scores,
                                                  keys_rows + offset * row_bytes, key_exponent, length, depth, scale2,
                                                  row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neonbfdot_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp6e2m3_neon_(output_row, scores, values_rows + offset * row_bytes,
                                                      value_exponent, length, depth, row_bytes);
}

/** Folds one widened tile of a cached MXFP6E3M2 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp6e3m2_neonbfdot_(
    nk_u16_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp6e3m2_neon_(query_row_codes, query_row_scales, scores,
                                                  keys_rows + offset * row_bytes, key_exponent, length, depth, scale2,
                                                  row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neonbfdot_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp6e3m2_neon_(output_row, scores, values_rows + offset * row_bytes,
                                                      value_exponent, length, depth, row_bytes);
}

/** Folds one widened tile of a cached MXFP8E4M3 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp8e4m3_neonbfdot_(
    nk_u16_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp8e4m3_neon_(query_row_codes, query_row_scales, scores,
                                                  keys_rows + offset * row_bytes, key_exponent, length, depth, scale2,
                                                  row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neonbfdot_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp8e4m3_neon_(output_row, scores, values_rows + offset * row_bytes,
                                                      value_exponent, length, depth, row_bytes);
}

/** Folds one widened tile of a cached MXFP8E5M2 plane pair, keys @p tile_start onward, into
 *  @p output_row for the keys @p key_begin up to @p key_end the row sees: scores from the rebased
 *  @p query_row against @p keys_tile or exactly from the raw rows, the online softmax over
 *  @p running_max2 and @p running_sum, and the values from @p values_tile or the raw rows. */
NUMKONG_INLINE void nk_attention_tile_mxfp8e5m2_neonbfdot_(
    nk_u16_t const *query_row, nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, int rebased_scores,
    nk_f32_t rebased_scale2, nk_f32_t scale2, nk_byte_t const *keys_rows, nk_byte_t const *values_rows,
    nk_u16_t const *keys_tile, nk_u16_t const *values_tile, nk_size_t tile_start, nk_size_t tile_length,
    nk_size_t key_begin, nk_size_t key_end, nk_i8_t key_exponent, nk_i8_t value_exponent, nk_size_t depth,
    nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2, nk_f32_t *running_sum) {
    nk_size_t const first = nk_max_of_two(tile_start, key_begin);
    nk_size_t const last = nk_min_of_two(tile_start + tile_length, key_end);
    if (first >= last) return;
    nk_size_t const offset = first - tile_start, length = last - first, tile_row_bytes = depth * sizeof(nk_bf16_t);
    if (rebased_scores)
        nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, (nk_byte_t const *)(keys_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_scores_exact_mxfp8e5m2_neon_(query_row_codes, query_row_scales, scores,
                                                  keys_rows + offset * row_bytes, key_exponent, length, depth, scale2,
                                                  row_bytes);
    nk_f32_t const correction = nk_attention_softmax_panel_neon_(scores, length, rebased_scores ? rebased_scale2 : 1,
                                                                 running_max2, running_sum);
    nk_attention_scale_row_neon_(output_row, depth, correction);
    if (value_exponent != nk_attention_raw_plane_k)
        nk_attention_weighted_sum_bf16_neonbfdot_(output_row, scores, (nk_byte_t const *)(values_tile + offset * depth),
                                                  length, depth, tile_row_bytes);
    else
        nk_attention_weighted_sum_raw_mxfp8e5m2_neon_(output_row, scores, values_rows + offset * row_bytes,
                                                      value_exponent, length, depth, row_bytes);
}

/** Block scratch of the NEON-BF16 backward: a panel of key pairs, one 16-row block's BF16 Q and dO
 *  rows, their channel-pair transposes and row pairs, its six per-row values, the P and dS strips
 *  of one key tile, and the dS key pairs of the panel. */
NUMKONG_INLINE nk_size_t nk_attention_backward_scratch_bf16_neonbfdot_(nk_size_t depth) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8), rows = nk_attention_backward_rows_neon_k;
    nk_size_t const panel = nk_attention_panel_neonbfdot_k + nk_attention_backward_keys_neon_k;
    return panel * depth_padded * sizeof(nk_bf16_t) + 6 * rows * depth_padded * sizeof(nk_bf16_t) +
           6 * rows * sizeof(nk_f32_t) + 2 * nk_attention_backward_keys_neon_k * rows * sizeof(nk_bf16_t) +
           panel / 2 * rows * sizeof(nk_u32_t);
}

/** BF16 workspace of the NEON-BF16 backward: its block scratch, or NEON's past the depth limit. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_bf16_neonbfdot_(nk_size_t depth) {
    return depth > nk_attention_max_depth_neonbfdot_k ? nk_attention_backward_bytes_bf16_neon_(depth)
                                                      : nk_attention_backward_scratch_bf16_neonbfdot_(depth);
}

/** MX workspace of the NEON-BF16 backward at every depth: the block scratch, then a panel of key
 *  rows and one of value rows, rebased into BF16. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_mx_neonbfdot_(nk_size_t depth) {
    return nk_attention_backward_scratch_bf16_neonbfdot_(depth) +
           2 * nk_attention_panel_neonbfdot_k * depth * sizeof(nk_bf16_t);
}

/** Adds one channel pair of Sᵀ and dPᵀ for eight block rows: the pairs of four keys and values,
 *  broadcast in @p keys_bf16x8 and @p values_bf16x8, dotted with that pair's rows of Qᵀ and dOᵀ. */
NUMKONG_INLINE void nk_attention_backward_channels_bf16x8x2_neonbfdot_(
    nk_u32_t const *queries, nk_u32_t const *gradients, bfloat16x8_t const keys_bf16x8[4],
    bfloat16x8_t const values_bf16x8[4], float32x4_t scores_f32x4[4][2], float32x4_t products_f32x4[4][2]) {
    bfloat16x8_t const query0_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(queries));
    bfloat16x8_t const query1_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(queries + 4));
    bfloat16x8_t const gradient0_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(gradients));
    bfloat16x8_t const gradient1_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(gradients + 4));
    for (nk_size_t key = 0; key < 4; key++) {
        scores_f32x4[key][0] = vbfdotq_f32(scores_f32x4[key][0], keys_bf16x8[key], query0_bf16x8);
        scores_f32x4[key][1] = vbfdotq_f32(scores_f32x4[key][1], keys_bf16x8[key], query1_bf16x8);
        products_f32x4[key][0] = vbfdotq_f32(products_f32x4[key][0], values_bf16x8[key], gradient0_bf16x8);
        products_f32x4[key][1] = vbfdotq_f32(products_f32x4[key][1], values_bf16x8[key], gradient1_bf16x8);
    }
}

/** Adds one row pair to dV and dK of four keys over eight channels: each key's P and dS of the
 *  pair, broadcast in @p weights_bf16x8 and @p score_gradients_bf16x8, dotted with its dO and Q. */
NUMKONG_INLINE void nk_attention_backward_rows_bf16x8x2_neonbfdot_(nk_u32_t const *gradient_pairs,
                                                                   nk_u32_t const *query_pairs,
                                                                   bfloat16x8_t const weights_bf16x8[4],
                                                                   bfloat16x8_t const score_gradients_bf16x8[4],
                                                                   float32x4_t value_gradients_f32x4[4][2],
                                                                   float32x4_t key_gradients_f32x4[4][2]) {
    bfloat16x8_t const gradient0_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(gradient_pairs));
    bfloat16x8_t const gradient1_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(gradient_pairs + 4));
    bfloat16x8_t const query0_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(query_pairs));
    bfloat16x8_t const query1_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(query_pairs + 4));
    for (nk_size_t key = 0; key < 4; key++) {
        value_gradients_f32x4[key][0] = vbfdotq_f32(value_gradients_f32x4[key][0], weights_bf16x8[key],
                                                    gradient0_bf16x8);
        value_gradients_f32x4[key][1] = vbfdotq_f32(value_gradients_f32x4[key][1], weights_bf16x8[key],
                                                    gradient1_bf16x8);
        key_gradients_f32x4[key][0] = vbfdotq_f32(key_gradients_f32x4[key][0], score_gradients_bf16x8[key],
                                                  query0_bf16x8);
        key_gradients_f32x4[key][1] = vbfdotq_f32(key_gradients_f32x4[key][1], score_gradients_bf16x8[key],
                                                  query1_bf16x8);
    }
}

/** @p values_f32x4 with finite lanes past BF16's largest clamped to it with their sign, so their
 *  BF16 rounding stays finite; infinities and NaNs pass unchanged. */
NUMKONG_INLINE float32x4_t nk_attention_backward_clamp_bf16_f32x4_neonbfdot_(float32x4_t values_f32x4) {
    nk_fui16_t largest;
    largest.bf = NUMKONG_BF16_MAX;
    uint32x4_t const largest_u32x4 = vdupq_n_u32((nk_u32_t)largest.u << 16);
    uint32x4_t const past_u32x4 = vandq_u32(vcagtq_f32(values_f32x4, vreinterpretq_f32_u32(largest_u32x4)),
                                            vcaltq_f32(values_f32x4, vdupq_n_f32(NUMKONG_F32_INF)));
    float32x4_t const signed_largest_f32x4 = vbslq_f32(vdupq_n_u32(0x80000000u), values_f32x4,
                                                       vreinterpretq_f32_u32(largest_u32x4));
    return vbslq_f32(past_u32x4, signed_largest_f32x4, values_f32x4);
}

/** @c nk_attention_backward_recenter_f32x4_neon_ over the once-rounded BF16 dO rows at
 *  @p gradient_rows and a BF16 V row, both padded with zeros to @p depth_padded, the row taking
 *  @p value_high and @p value_low as dPᵀ does. */
NUMKONG_INLINE float32x4_t nk_attention_backward_recenter_bf16x4_neonbfdot_(
    float32x4_t score_gradient_f32x4, float32x4_t weight_f32x4, nk_u16_t const *gradient_rows, nk_size_t depth_padded,
    nk_u16_t const *value_row, nk_f32_t const *const *output_rows, nk_size_t depth, nk_f32_t scale, nk_f32_t value_high,
    nk_f32_t value_low) {
    if (vminvq_u32(vcaltq_f32(score_gradient_f32x4, vdupq_n_f32(NUMKONG_F32_INF)))) return score_gradient_f32x4;
    float32x4_t const infinity_f32x4 = vdupq_n_f32(NUMKONG_F32_INF);
    int32x4_t const none_i32x4 = vdupq_n_s32(-(1 << 30));
    nk_f32_t gradients[4], weights[4];
    vst1q_f32(gradients, score_gradient_f32x4), vst1q_f32(weights, weight_f32x4);
    for (nk_size_t lane = 0; lane < 4; lane++) {
        if (!output_rows[lane] || nk_f32_is_finite_serial_(gradients[lane])) continue;
        nk_u16_t const *gradient_row = gradient_rows + lane * depth_padded;
        uint32x4_t finite_u32x4 = vdupq_n_u32(~0u);
        int32x4_t largest_i32x4 = none_i32x4;
        // The first pass finds the largest term and the operands' finiteness, and discards its sum
        for (int pass = 0; pass < 2; pass++) {
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = vmaxvq_s32(largest_i32x4) - FLT_MAX_EXP / 2;
            float32x4_t sum_f32x4 = vdupq_n_f32(0), compensation_f32x4 = vdupq_n_f32(0);
            for (nk_size_t channel = 0; channel < depth; channel += 4) {
                float32x4_t const value_f32x4 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(value_row + channel), 16));
                float32x4_t const gradient_f32x4 = vreinterpretq_f32_u32(
                    vshll_n_u16(vld1_u16(gradient_row + channel), 16));
                float32x4_t const output_f32x4 = vreinterpretq_f32_u32(
                    nk_dots_load_b32x4_neon_((nk_u32_t const *)output_rows[lane] + channel, depth - channel));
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

/** Whether every one of @p count BF16 values at @p values, a multiple of 8, is finite. */
NUMKONG_INLINE int nk_attention_backward_finite_bf16_neonbfdot_(nk_u16_t const *values, nk_size_t count) {
    uint16x8_t special_u16x8 = vdupq_n_u16(0);
    for (nk_size_t index = 0; index < count; index += 8)
        special_u16x8 = vorrq_u16(
            special_u16x8, vceqq_u16(vandq_u16(vld1q_u16(values + index), vdupq_n_u16(0x7F80)), vdupq_n_u16(0x7F80)));
    return vmaxvq_u16(special_u16x8) == 0;
}

/** The F32 values of the first or second row of four BF16 row pairs @p pairs, by @p second. */
NUMKONG_INLINE float32x4_t nk_attention_backward_pair_row_bf16_neonbfdot_(uint32x4_t pairs_u32x4, int second) {
    return vreinterpretq_f32_u32(second ? vandq_u32(pairs_u32x4, vdupq_n_u32(0xFFFF0000u))
                                        : vshlq_n_u32(pairs_u32x4, 16));
}

/** Adds one block row, the first or second of the row pairs at @p gradient_pairs and @p query_pairs
 *  by @p second, to dV and dK over eight channels of the live keys of the tile from @p tile_first
 *  that it sees, by F32 FMA on its BF16 P at @p weights, each key @p rows apart, and its BF16 dS
 *  from the key-pair lanes at @p score_gradient_pairs, Q · dS first and then @p query_high and
 *  @p query_low, as serial multiplies. */
NUMKONG_INLINE void nk_attention_backward_keys_masked_bf16x8x4_neonbfdot_(
    nk_u32_t const *gradient_pairs, nk_u32_t const *query_pairs, int second, nk_u16_t const *weights,
    nk_u16_t const *score_gradient_pairs, nk_size_t rows, nk_i32_t visible_begin, nk_i32_t visible_end,
    nk_size_t tile_first, nk_size_t tile_live, nk_f32_t query_high, nk_f32_t query_low,
    float32x4_t value_gradients_f32x4[4][2], float32x4_t key_gradients_f32x4[4][2]) {
    float32x4_t gradient_f32x4[2], query_f32x4[2];
    for (nk_size_t part = 0; part < 2; part++)
        gradient_f32x4[part] = nk_attention_backward_pair_row_bf16_neonbfdot_(vld1q_u32(gradient_pairs + part * 4),
                                                                              second),
        query_f32x4[part] = nk_attention_backward_pair_row_bf16_neonbfdot_(vld1q_u32(query_pairs + part * 4), second);
    for (nk_size_t key = 0; key < tile_live; key++) {
        nk_i32_t const position = (nk_i32_t)(tile_first + key);
        if (position < visible_begin || position >= visible_end) continue;
        nk_fui32_t weight, gradient;
        weight.u = (nk_u32_t)weights[key * rows] << 16;
        gradient.u = (nk_u32_t)score_gradient_pairs[key / 2 * rows * 2 + key % 2] << 16;
        for (nk_size_t part = 0; part < 2; part++)
            value_gradients_f32x4[key][part] = vfmaq_n_f32(value_gradients_f32x4[key][part], gradient_f32x4[part],
                                                           weight.f),
            key_gradients_f32x4[key][part] = vfmaq_n_f32(
                key_gradients_f32x4[key][part], vmulq_n_f32(vmulq_n_f32(query_f32x4[part], gradient.f), query_high),
                query_low);
    }
}

/** Adds the key at @p position, the first or second of the key pairs at @p key_pair by @p second,
 *  over @p parts quads of channels, times the BF16 dS of four rows from @p gradients, two apart,
 *  into the dQ accumulators of those of the rows that see it, by F32 FMA. */
NUMKONG_INLINE void nk_attention_backward_queries_masked_bf16x8x4_neonbfdot_(
    nk_u32_t const *key_pair, int second, nk_size_t parts, nk_u16_t const *gradients, nk_i32_t const *visible_begin,
    nk_i32_t const *visible_end, nk_i32_t position, float32x4_t accumulators_f32x4[4][4]) {
    float32x4_t key_f32x4[4];
    for (nk_size_t part = 0; part < parts; part++)
        key_f32x4[part] = nk_attention_backward_pair_row_bf16_neonbfdot_(vld1q_u32(key_pair + part * 4), second);
    for (nk_size_t row = 0; row < 4; row++) {
        if (position < visible_begin[row] || position >= visible_end[row]) continue;
        nk_fui32_t gradient;
        gradient.u = (nk_u32_t)gradients[2 * row] << 16;
        for (nk_size_t part = 0; part < parts; part++)
            accumulators_f32x4[row][part] = vfmaq_n_f32(accumulators_f32x4[row][part], key_f32x4[part], gradient.f);
    }
}

/** One key tile of a NEON-BF16 backward block: Sᵀ and dPᵀ through @c BFDOT for four keys against
 *  the block's 16 rows, eight at a time, from channel pairs of the BF16 key and value rows of the
 *  panel from @p key_first at @p keys and @p values, their weights P and score gradients dS rounded
 *  once to BF16, then dV and dK over the block's row pairs. Keys past @p tile_live repeat the last
 *  live row; they are invisible and never stored. Scores take each row's shift beside @p row_scale2
 *  twice, then its @p row_scale2, and dPᵀ @p product_high times @p product_low; the dS strip dK
 *  reads takes each row's @p query_high times @p query_low, its key pairs dQ reads not.
 *  Unless @p finite_rows, a row adds only to the keys it sees wherever some row misses a key, by
 *  F32 FMA on the same BF16 operands. The BF16 dO rows and @p output_rows serve
 *  @c nk_attention_backward_recenter_bf16x4_neonbfdot_. */
NUMKONG_INLINE void nk_attention_backward_tile_bf16x8x4_neonbfdot_(
    nk_bf16_t const *keys, nk_bf16_t const *values, nk_size_t tile_first, nk_size_t tile_live, nk_size_t key_first,
    nk_size_t depth, nk_size_t live_rows, nk_u16_t const *gradient_rows, nk_f32_t const *const *output_rows,
    nk_u32_t const *queries_transposed, nk_u32_t const *gradients_transposed, nk_u32_t const *query_pairs,
    nk_u32_t const *gradient_pairs, nk_f32_t const *log_sum_exp2, nk_f32_t const *row_dots,
    nk_i32_t const *visible_begin, nk_i32_t const *visible_end, nk_f32_t scale, nk_f32_t const *row_scale2,
    nk_f32_t product_high, nk_f32_t product_low, nk_f32_t const *query_high, nk_f32_t const *query_low,
    nk_bf16_t *weights, nk_bf16_t *score_gradients, nk_u32_t *score_gradient_pairs, nk_f32_t *key_gradient_rows,
    nk_f32_t *value_gradient_rows, nk_size_t gradient_stride_floats, int finite_rows) {
    nk_size_t const rows = nk_attention_backward_rows_neon_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_u32_t const *key_rows[4], *value_rows[4];
    for (nk_size_t key = 0; key < 4; key++) {
        nk_size_t const offset = (tile_first - key_first + (key < tile_live ? key : tile_live - 1)) * depth_padded;
        key_rows[key] = (nk_u32_t const *)(keys + offset);
        value_rows[key] = (nk_u32_t const *)(values + offset);
    }
    uint32x4_t out_of_range_u32x4 = vdupq_n_u32(0);
    float32x4_t const smallest_normal_f32x4 = vdupq_n_f32(
        nk_f32_power_of_two_serial_(1 - nk_f32_exponent_serial_(NUMKONG_F32_MIN)));
    for (nk_size_t half = 0; half < rows; half += 8) {
        float32x4_t scores_f32x4[4][2], products_f32x4[4][2];
        bfloat16x8_t lane_keys_bf16x8[4], lane_values_bf16x8[4];
        for (nk_size_t key = 0; key < 4; key++)
            for (nk_size_t part = 0; part < 2; part++)
                scores_f32x4[key][part] = vdupq_n_f32(0), products_f32x4[key][part] = vdupq_n_f32(0);
        nk_u32_t const *queries = queries_transposed + half, *gradients = gradients_transposed + half;
        for (nk_size_t pair = 0; pair < depth_padded / 2; pair += 4) {
            uint32x4_t keys_u32x4[4], values_u32x4[4];
            for (nk_size_t key = 0; key < 4; key++)
                keys_u32x4[key] = vld1q_u32(key_rows[key] + pair),
                values_u32x4[key] = vld1q_u32(value_rows[key] + pair);
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(keys_u32x4[key], 0)),
                lane_values_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(values_u32x4[key], 0));
            nk_attention_backward_channels_bf16x8x2_neonbfdot_(queries + pair * rows, gradients + pair * rows,
                                                               lane_keys_bf16x8, lane_values_bf16x8, scores_f32x4,
                                                               products_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(keys_u32x4[key], 1)),
                lane_values_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(values_u32x4[key], 1));
            nk_attention_backward_channels_bf16x8x2_neonbfdot_(queries + (pair + 1) * rows,
                                                               gradients + (pair + 1) * rows, lane_keys_bf16x8,
                                                               lane_values_bf16x8, scores_f32x4, products_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(keys_u32x4[key], 2)),
                lane_values_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(values_u32x4[key], 2));
            nk_attention_backward_channels_bf16x8x2_neonbfdot_(queries + (pair + 2) * rows,
                                                               gradients + (pair + 2) * rows, lane_keys_bf16x8,
                                                               lane_values_bf16x8, scores_f32x4, products_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_keys_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(keys_u32x4[key], 3)),
                lane_values_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(values_u32x4[key], 3));
            nk_attention_backward_channels_bf16x8x2_neonbfdot_(queries + (pair + 3) * rows,
                                                               gradients + (pair + 3) * rows, lane_keys_bf16x8,
                                                               lane_values_bf16x8, scores_f32x4, products_f32x4);
        }
        // The value plane's power applies to dPᵀ as serial's does, in two exact steps
        for (nk_size_t key = 0; key < 4; key++)
            for (nk_size_t part = 0; part < 2; part++) {
                float32x4_t const shift_f32x4 = vld1q_f32(row_scale2 + rows + half + part * 4);
                products_f32x4[key][part] = vmulq_n_f32(vmulq_n_f32(products_f32x4[key][part], product_high),
                                                        product_low),
                scores_f32x4[key][part] = vmulq_f32(vmulq_f32(scores_f32x4[key][part], shift_f32x4), shift_f32x4);
            }
        for (nk_size_t key = 0; key < 4; key += 2)
            for (nk_size_t part = 0; part < 2; part++) {
                nk_size_t const row = half + part * 4;
                float32x4_t const row_scale2_f32x4 = vld1q_f32(row_scale2 + row);
                float32x4_t const query_high_f32x4 = vld1q_f32(query_high + row),
                                  query_low_f32x4 = vld1q_f32(query_low + row);
                float32x4_t first_weight_f32x4, first_gradient_f32x4, second_weight_f32x4, second_gradient_f32x4;
                nk_attention_backward_weights_f32x4_neon_(scores_f32x4[key][part], products_f32x4[key][part],
                                                          tile_first + key, log_sum_exp2 + row, row_dots + row,
                                                          visible_begin + row, visible_end + row, scale,
                                                          row_scale2_f32x4, &first_weight_f32x4, &first_gradient_f32x4);
                nk_attention_backward_weights_f32x4_neon_(
                    scores_f32x4[key + 1][part], products_f32x4[key + 1][part], tile_first + key + 1,
                    log_sum_exp2 + row, row_dots + row, visible_begin + row, visible_end + row, scale, row_scale2_f32x4,
                    &second_weight_f32x4, &second_gradient_f32x4);
                first_gradient_f32x4 = nk_attention_backward_recenter_bf16x4_neonbfdot_(
                    first_gradient_f32x4, first_weight_f32x4, (nk_u16_t const *)gradient_rows + row * depth_padded,
                    depth_padded, (nk_u16_t const *)value_rows[key], output_rows + row, depth, scale, product_high,
                    product_low);
                second_gradient_f32x4 = nk_attention_backward_recenter_bf16x4_neonbfdot_(
                    second_gradient_f32x4, second_weight_f32x4, (nk_u16_t const *)gradient_rows + row * depth_padded,
                    depth_padded, (nk_u16_t const *)value_rows[key + 1], output_rows + row, depth, scale, product_high,
                    product_low);
                bfloat16x4_t const first_bf16x4 = vcvt_bf16_f32(
                    nk_attention_backward_clamp_bf16_f32x4_neonbfdot_(first_gradient_f32x4));
                bfloat16x4_t const second_bf16x4 = vcvt_bf16_f32(
                    nk_attention_backward_clamp_bf16_f32x4_neonbfdot_(second_gradient_f32x4));
                vst1_bf16((bfloat16_t *)(weights + key * rows + row),
                          vcvt_bf16_f32(nk_attention_backward_clamp_bf16_f32x4_neonbfdot_(first_weight_f32x4)));
                vst1_bf16((bfloat16_t *)(weights + (key + 1) * rows + row),
                          vcvt_bf16_f32(nk_attention_backward_clamp_bf16_f32x4_neonbfdot_(second_weight_f32x4)));
                // Q rows stay under their bases, so dK's dS takes them back before its one rounding
                float32x4_t const first_scaled_f32x4 = vmulq_f32(vmulq_f32(first_gradient_f32x4, query_high_f32x4),
                                                                 query_low_f32x4);
                float32x4_t const second_scaled_f32x4 = vmulq_f32(vmulq_f32(second_gradient_f32x4, query_high_f32x4),
                                                                  query_low_f32x4);
                float32x4_t const infinity_f32x4 = vdupq_n_f32(NUMKONG_F32_INF);
                out_of_range_u32x4 = vorrq_u32(out_of_range_u32x4,
                                               vbicq_u32(vcaltq_f32(first_gradient_f32x4, infinity_f32x4),
                                                         vcaltq_f32(first_scaled_f32x4, infinity_f32x4)));
                out_of_range_u32x4 = vorrq_u32(out_of_range_u32x4,
                                               vbicq_u32(vcaltq_f32(second_gradient_f32x4, infinity_f32x4),
                                                         vcaltq_f32(second_scaled_f32x4, infinity_f32x4)));
                out_of_range_u32x4 = vorrq_u32(out_of_range_u32x4,
                                               vandq_u32(vcaltq_f32(first_scaled_f32x4, smallest_normal_f32x4),
                                                         vmvnq_u32(vceqzq_f32(first_gradient_f32x4))));
                out_of_range_u32x4 = vorrq_u32(out_of_range_u32x4,
                                               vandq_u32(vcaltq_f32(second_scaled_f32x4, smallest_normal_f32x4),
                                                         vmvnq_u32(vceqzq_f32(second_gradient_f32x4))));
                vst1_bf16((bfloat16_t *)(score_gradients + key * rows + row),
                          vcvt_bf16_f32(nk_attention_backward_clamp_bf16_f32x4_neonbfdot_(first_scaled_f32x4)));
                vst1_bf16((bfloat16_t *)(score_gradients + (key + 1) * rows + row),
                          vcvt_bf16_f32(nk_attention_backward_clamp_bf16_f32x4_neonbfdot_(second_scaled_f32x4)));
                uint16x4x2_t const interleaved_u16x4x2 = vzip_u16(vreinterpret_u16_bf16(first_bf16x4),
                                                                  vreinterpret_u16_bf16(second_bf16x4));
                vst1q_u16((nk_u16_t *)(score_gradient_pairs + ((tile_first - key_first) / 2 + key / 2) * rows + row),
                          vcombine_u16(interleaved_u16x4x2.val[0], interleaved_u16x4x2.val[1]));
            }
    }
    // Zero weights of unseen keys times an infinite or NaN Q or dO would still be NaN; dS times
    // a query base can overflow or fall below normal where dS · Q does not, so such tiles take Q
    // first, as serial multiplies
    int const masked = vmaxvq_u32(out_of_range_u32x4) != 0 ||
                       (!finite_rows && !nk_attention_backward_covered_serial_(visible_begin, visible_end, live_rows,
                                                                               tile_first, tile_first + tile_live));
    nk_u16_t const *weight_bits = (nk_u16_t const *)weights;
    nk_u16_t const *pair_bits = (nk_u16_t const *)(score_gradient_pairs + (tile_first - key_first) / 2 * rows);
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
        for (nk_size_t row = 0; masked && row < live_rows; row++)
            nk_attention_backward_keys_masked_bf16x8x4_neonbfdot_(
                gradient_pairs + row / 2 * depth_padded + channel, query_pairs + row / 2 * depth_padded + channel,
                (int)(row % 2), weight_bits + row, pair_bits + row * 2, rows, visible_begin[row], visible_end[row],
                tile_first, tile_live, query_high[row], query_low[row], value_gradients_f32x4, key_gradients_f32x4);
        // Rows past the live ones hold zeros, so whole quads of row pairs add nothing from them
        for (nk_size_t pair = 0; !masked && 2 * pair < live_rows; pair += 4) {
            uint32x4_t weights_u32x4[4], score_gradients_u32x4[4];
            bfloat16x8_t lane_weights_bf16x8[4], lane_gradients_bf16x8[4];
            for (nk_size_t key = 0; key < 4; key++)
                weights_u32x4[key] = vld1q_u32((nk_u32_t const *)(weights + key * rows) + pair),
                score_gradients_u32x4[key] = vld1q_u32((nk_u32_t const *)(score_gradients + key * rows) + pair);
            nk_u32_t const *gradient_pair = gradient_pairs + pair * depth_padded + channel;
            nk_u32_t const *query_pair = query_pairs + pair * depth_padded + channel;
            for (nk_size_t key = 0; key < 4; key++)
                lane_weights_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(weights_u32x4[key], 0)),
                lane_gradients_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(score_gradients_u32x4[key], 0));
            nk_attention_backward_rows_bf16x8x2_neonbfdot_(gradient_pair, query_pair, lane_weights_bf16x8,
                                                           lane_gradients_bf16x8, value_gradients_f32x4,
                                                           key_gradients_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_weights_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(weights_u32x4[key], 1)),
                lane_gradients_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(score_gradients_u32x4[key], 1));
            nk_attention_backward_rows_bf16x8x2_neonbfdot_(gradient_pair + depth_padded, query_pair + depth_padded,
                                                           lane_weights_bf16x8, lane_gradients_bf16x8,
                                                           value_gradients_f32x4, key_gradients_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_weights_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(weights_u32x4[key], 2)),
                lane_gradients_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(score_gradients_u32x4[key], 2));
            nk_attention_backward_rows_bf16x8x2_neonbfdot_(
                gradient_pair + 2 * depth_padded, query_pair + 2 * depth_padded, lane_weights_bf16x8,
                lane_gradients_bf16x8, value_gradients_f32x4, key_gradients_f32x4);
            for (nk_size_t key = 0; key < 4; key++)
                lane_weights_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(weights_u32x4[key], 3)),
                lane_gradients_bf16x8[key] = vreinterpretq_bf16_u32(vdupq_laneq_u32(score_gradients_u32x4[key], 3));
            nk_attention_backward_rows_bf16x8x2_neonbfdot_(
                gradient_pair + 3 * depth_padded, query_pair + 3 * depth_padded, lane_weights_bf16x8,
                lane_gradients_bf16x8, value_gradients_f32x4, key_gradients_f32x4);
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

/** dQ of four block rows over the key pairs @p pair_begin up to @p pair_end of the panel from key
 *  @p key_begin: their dS pairs, one lane per row, dotted with key pairs through @c BFDOT, 16
 *  channels at a time. Unless @p finite_keys, a row adds only the keys it sees, by F32 FMA on the
 *  same BF16 operands, wherever one of the four misses a key of the pairs. */
NUMKONG_INLINE void nk_attention_backward_queries_bf16x8x4_neonbfdot_(
    nk_u32_t const *key_pairs, nk_u32_t const *score_gradient_pairs, nk_size_t key_begin, nk_size_t pair_begin,
    nk_size_t pair_end, nk_size_t depth, nk_i32_t const *visible_begin, nk_i32_t const *visible_end, int finite_keys,
    nk_size_t first_row, nk_f32_t *const query_gradient_rows[4]) {
    nk_size_t const rows = nk_attention_backward_rows_neon_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    int masked = 0;
    for (nk_size_t row = 0; !finite_keys && row < 4; row++)
        masked |= query_gradient_rows[row] &&
                  !nk_attention_backward_covered_serial_(visible_begin + first_row + row, visible_end + first_row + row,
                                                         1, key_begin + 2 * pair_begin, key_begin + 2 * pair_end);
    for (nk_size_t channel = 0; channel < depth_padded; channel += 16) {
        // Empty parts read at the chunk's start, as a pointer past the row is not formed
        nk_size_t counts[4], offsets[4];
        float32x4_t accumulators_f32x4[4][4];
        for (nk_size_t part = 0; part < 4; part++)
            counts[part] = depth > channel + part * 4 ? depth - channel - part * 4 : 0,
            offsets[part] = counts[part] ? part * 4 : 0;
        // Padded depths end on 8 channels, so a last chunk of 8 skips the dots of its second half
        nk_size_t const parts = channel + 8 < depth_padded ? 4 : 2;
        for (nk_size_t row = 0; row < 4; row++)
            for (nk_size_t part = 0; part < 4; part++)
                accumulators_f32x4[row][part] =
                    query_gradient_rows[row]
                        ? vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_(
                              (nk_u32_t const *)query_gradient_rows[row] + channel + offsets[part], counts[part]))
                        : vdupq_n_f32(0);
        for (nk_size_t pair = pair_begin; masked && pair < pair_end; pair++) {
            nk_u32_t const *key_pair = key_pairs + pair * depth_padded + channel;
            nk_u16_t const *gradients = (nk_u16_t const *)(score_gradient_pairs + pair * rows + first_row);
            for (nk_size_t second = 0; second < 2; second++)
                nk_attention_backward_queries_masked_bf16x8x4_neonbfdot_(
                    key_pair, (int)second, parts, gradients + second, visible_begin + first_row,
                    visible_end + first_row, (nk_i32_t)(key_begin + 2 * pair + second), accumulators_f32x4);
        }
        for (nk_size_t pair = pair_begin; !masked && pair < pair_end; pair++) {
            nk_u32_t const *key_pair = key_pairs + pair * depth_padded + channel;
            uint32x4_t const gradients_u32x4 = vld1q_u32(score_gradient_pairs + pair * rows + first_row);
            bfloat16x8_t const gradient_bf16x8[4] = {vreinterpretq_bf16_u32(vdupq_laneq_u32(gradients_u32x4, 0)),
                                                     vreinterpretq_bf16_u32(vdupq_laneq_u32(gradients_u32x4, 1)),
                                                     vreinterpretq_bf16_u32(vdupq_laneq_u32(gradients_u32x4, 2)),
                                                     vreinterpretq_bf16_u32(vdupq_laneq_u32(gradients_u32x4, 3))};
            for (nk_size_t part = 0; part < parts; part++) {
                bfloat16x8_t const keys_bf16x8 = vreinterpretq_bf16_u32(vld1q_u32(key_pair + part * 4));
                accumulators_f32x4[0][part] = vbfdotq_f32(accumulators_f32x4[0][part], gradient_bf16x8[0], keys_bf16x8);
                accumulators_f32x4[1][part] = vbfdotq_f32(accumulators_f32x4[1][part], gradient_bf16x8[1], keys_bf16x8);
                accumulators_f32x4[2][part] = vbfdotq_f32(accumulators_f32x4[2][part], gradient_bf16x8[2], keys_bf16x8);
                accumulators_f32x4[3][part] = vbfdotq_f32(accumulators_f32x4[3][part], gradient_bf16x8[3], keys_bf16x8);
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

/** Re-lays keys @p key_begin up to @p key_end of a BF16 key plane, rows @p depth_padded apart, as
 *  key pairs, a zero partner past the last key: (K[2m][c], K[2m+1][c]) at the dword m ·
 *  @p depth_padded + c. */
NUMKONG_INLINE void nk_attention_backward_key_pairs_bf16_neonbfdot_(nk_bf16_t const *keys_plane, nk_size_t key_begin,
                                                                    nk_size_t key_end, nk_size_t depth_padded,
                                                                    nk_u32_t *key_pairs) {
    for (nk_size_t pair = 0; key_begin + 2 * pair < key_end; pair++) {
        nk_u16_t const *first_row = (nk_u16_t const *)keys_plane + (key_begin + 2 * pair) * depth_padded;
        int const second_live = key_begin + 2 * pair + 1 < key_end;
        for (nk_size_t channel = 0; channel < depth_padded; channel += 8) {
            uint16x8_t const first_u16x8 = vld1q_u16(first_row + channel);
            uint16x8_t const second_u16x8 = second_live ? vld1q_u16(first_row + depth_padded + channel)
                                                        : vdupq_n_u16(0);
            nk_u16_t *pairs = (nk_u16_t *)(key_pairs + pair * depth_padded + channel);
            vst1q_u16(pairs, vzip1q_u16(first_u16x8, second_u16x8));
            vst1q_u16(pairs + 8, vzip2q_u16(first_u16x8, second_u16x8));
        }
    }
}

/** Rounds the F32 dO row @p output_gradient_row once into the BF16 @p gradient_row, zeroed past
 *  @p depth to @p depth_padded, and returns D = dO · O of the rounded dO against @p output_row. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_gradient_row_neonbfdot_(nk_f32_t const *output_gradient_row,
                                                                      nk_f32_t const *output_row, nk_size_t depth,
                                                                      nk_size_t depth_padded, nk_u16_t *gradient_row) {
    float32x4_t dot_f32x4 = vdupq_n_f32(0);
    for (nk_size_t channel = 0; channel < depth_padded; channel += 4) {
        nk_size_t const count = depth > channel ? depth - channel : 0, offset = count ? channel : 0;
        bfloat16x4_t const gradient_bf16x4 = vcvt_bf16_f32(nk_attention_backward_clamp_bf16_f32x4_neonbfdot_(
            vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_((nk_u32_t const *)output_gradient_row + offset, count))));
        dot_f32x4 = vfmaq_f32(
            dot_f32x4, vcvt_f32_bf16(gradient_bf16x4),
            vreinterpretq_f32_u32(nk_dots_load_b32x4_neon_((nk_u32_t const *)output_row + offset, count)));
        vst1_u16(gradient_row + channel, vreinterpret_u16_bf16(gradient_bf16x4));
    }
    return vaddvq_f32(dot_f32x4);
}

/** Stages rows @p block_first up to @p block_first + @p live_rows of a task's flattened (head, row)
 *  grid into the block scratch beside the BF16 Q rows its caller staged at @p query_rows, rows that
 *  see no key of the range zero: once-rounded dO rows, both channel-pair transposes and row pairs,
 *  and per-row values, each row's score multiplier @p score_scale times 2 to @p score_exponent and
 *  its query base with its power past F32's normal range kept apart, and each row's O in
 *  @p output_rows; sets the union of their visible keys clipped to @p key_begin up to @p key_end,
 *  empty when no row sees one. Q rows stay under their @p query_bases, when given, whose powers
 *  land in @p query_high and @p query_low for dK. */
NUMKONG_INLINE void nk_attention_backward_rows_bf16_neonbfdot_(
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t head_count, nk_size_t depth, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t first_token, nk_size_t first_head, nk_size_t row_count, nk_i64_t first_position, nk_size_t position_count,
    nk_diagonal_band_t band, nk_size_t block_first, nk_size_t live_rows, nk_size_t key_begin, nk_size_t key_end,
    nk_f32_t score_scale, nk_i32_t score_exponent, nk_i32_t const *query_bases, nk_bf16_t *query_rows,
    nk_f32_t **query_gradient_rows, nk_f32_t const **output_rows, nk_f32_t *query_high, nk_f32_t *query_low,
    nk_size_t *range_begin, nk_size_t *range_end) {
    nk_size_t const rows = nk_attention_backward_rows_neon_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const plane_values = rows * depth_padded;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_bf16_t *gradient_rows = query_rows + plane_values;
    nk_u32_t *queries_transposed = (nk_u32_t *)(gradient_rows + plane_values);
    nk_u32_t *gradients_transposed = queries_transposed + plane_values / 2;
    nk_u32_t *query_pairs = gradients_transposed + plane_values / 2, *gradient_pairs = query_pairs + plane_values / 2;
    nk_f32_t *log_sum_exp2 = (nk_f32_t *)(gradient_pairs + plane_values / 2), *row_dots = log_sum_exp2 + rows;
    nk_i32_t *visible_begin = (nk_i32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_f32_t *row_scale2 = (nk_f32_t *)(visible_end + rows), *row_shifts = row_scale2 + rows;
    *range_begin = key_end, *range_end = key_begin;
    for (nk_size_t row = 0; row < rows; row++) {
        nk_u16_t *query_row = (nk_u16_t *)query_rows + row * depth_padded;
        nk_u16_t *gradient_row = (nk_u16_t *)gradient_rows + row * depth_padded;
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
            for (nk_size_t channel = 0; channel < depth_padded; channel += 8)
                vst1q_u16(query_row + channel, vdupq_n_u16(0)), vst1q_u16(gradient_row + channel, vdupq_n_u16(0));
        }
        else {
            nk_size_t const first_output = token * output_stride_floats + head_index * depth;
            row_dots[row] = nk_attention_backward_gradient_row_neonbfdot_(
                output_gradient + first_output, output + first_output, depth, depth_padded, gradient_row);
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
        for (nk_size_t pair = 0; pair < depth_padded / 2; pair += 4) {
            uint32x4_t query_u32x4[4], gradient_u32x4[4];
            for (nk_size_t row = 0; row < 4; row++)
                query_u32x4[row] = vld1q_u32((nk_u32_t const *)(query_rows + (group + row) * depth_padded) + pair),
                gradient_u32x4[row] = vld1q_u32((nk_u32_t const *)(gradient_rows + (group + row) * depth_padded) +
                                                pair);
            nk_dots_transpose_b32x4x4_neon_(query_u32x4);
            nk_dots_transpose_b32x4x4_neon_(gradient_u32x4);
            for (nk_size_t lane = 0; lane < 4; lane++)
                vst1q_u32(queries_transposed + (pair + lane) * rows + group, query_u32x4[lane]),
                    vst1q_u32(gradients_transposed + (pair + lane) * rows + group, gradient_u32x4[lane]);
        }
    for (nk_size_t pair = 0; pair < rows / 2; pair++)
        for (nk_size_t channel = 0; channel < depth_padded; channel += 8) {
            nk_size_t const first = 2 * pair * depth_padded + channel;
            uint16x8_t const query_first_u16x8 = vld1q_u16((nk_u16_t const *)query_rows + first);
            uint16x8_t const query_second_u16x8 = vld1q_u16((nk_u16_t const *)query_rows + first + depth_padded);
            uint16x8_t const gradient_first_u16x8 = vld1q_u16((nk_u16_t const *)gradient_rows + first);
            uint16x8_t const gradient_second_u16x8 = vld1q_u16((nk_u16_t const *)gradient_rows + first + depth_padded);
            nk_u16_t *query_pair = (nk_u16_t *)(query_pairs + pair * depth_padded + channel);
            nk_u16_t *gradient_pair = (nk_u16_t *)(gradient_pairs + pair * depth_padded + channel);
            vst1q_u16(query_pair, vzip1q_u16(query_first_u16x8, query_second_u16x8));
            vst1q_u16(query_pair + 8, vzip2q_u16(query_first_u16x8, query_second_u16x8));
            vst1q_u16(gradient_pair, vzip1q_u16(gradient_first_u16x8, gradient_second_u16x8));
            vst1q_u16(gradient_pair + 8, vzip2q_u16(gradient_first_u16x8, gradient_second_u16x8));
        }
}

/** The BF16 Q rows of a NEON-BF16 backward block within @p workspace, past the panel's key pairs,
 *  which each dtype's driver stages for @c nk_attention_backward_block_bf16_neonbfdot_. */
NUMKONG_INLINE nk_u16_t *nk_attention_backward_query_rows_neonbfdot_(nk_byte_t *workspace, nk_size_t depth) {
    return (nk_u16_t *)(workspace + (nk_attention_panel_neonbfdot_k + nk_attention_backward_keys_neon_k) *
                                        nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_bf16_t));
}

/**
 *  @brief One 16-row block from @p block_first of task @p task_index's flattened (head, row) grid
 *      against keys @p key_begin up to @p key_end, whose BF16 rows padded to 8 start at @p keys and
 *      @p values, adding into gradients zeroed by @c nk_attention_backward_zero_neon_.
 *
 *  Once the caller staged the block's live BF16 Q rows and the panel's key pairs in @p workspace,
 *  stages dO and the per-row values, then runs the key tiles over the band's keys, widened to an
 *  even first key so the tiles' dS pairs line up with the panel's key pairs, and dQ over them.
 *  Scores take @p score_scale times 2 to @p score_exponent and each row's entry of @p query_bases,
 *  when given, and dPᵀ 2 to @p value_exponent, as @c nk_attention_backward_block_f32_neon_ does;
 *  @p finite_keys tells whether the key rows of the panel hold only finite values.
 */
NUMKONG_INLINE void nk_attention_backward_block_bf16_neonbfdot_(
    void const *key_value_packed, nk_bf16_t const *keys, nk_bf16_t const *values, int finite_keys,
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_f32_t score_scale, nk_i32_t score_exponent,
    nk_i32_t const *query_bases, nk_i32_t value_exponent, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t block_first, nk_byte_t *workspace) {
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
    nk_size_t const head_group_size = head_count / key_value_head_count, grid_rows = head_group_size * row_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8), rows = nk_attention_backward_rows_neon_k;
    nk_size_t const tile_keys = nk_attention_backward_keys_neon_k, plane_values = rows * depth_padded;
    nk_size_t const live_rows = grid_rows - block_first < rows ? grid_rows - block_first : rows;
    nk_u32_t const *key_pairs = (nk_u32_t const *)workspace;
    nk_bf16_t *query_rows = (nk_bf16_t *)nk_attention_backward_query_rows_neonbfdot_(workspace, depth);
    nk_u32_t const *queries_transposed = (nk_u32_t const *)(query_rows + 2 * plane_values);
    nk_u32_t const *gradients_transposed = queries_transposed + plane_values / 2;
    nk_u32_t const *query_pairs = gradients_transposed + plane_values / 2;
    nk_u32_t const *gradient_pairs = query_pairs + plane_values / 2;
    nk_f32_t const *log_sum_exp2 = (nk_f32_t const *)(gradient_pairs + plane_values / 2);
    nk_f32_t const *row_dots = log_sum_exp2 + rows;
    nk_i32_t const *visible_begin = (nk_i32_t const *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_f32_t const *row_scale2 = (nk_f32_t const *)(visible_end + rows);
    nk_bf16_t *weights = (nk_bf16_t *)(row_scale2 + 2 * rows), *score_gradients = weights + tile_keys * rows;
    nk_u32_t *score_gradient_pairs = (nk_u32_t *)(score_gradients + tile_keys * rows);
    nk_f32_t product_high, product_low;
    nk_attention_backward_powers_neon_(value_exponent, &product_high, &product_low);
    nk_size_t range_begin, range_end;
    nk_f32_t *query_gradient_rows[nk_attention_backward_rows_neon_k];
    nk_f32_t const *output_rows[nk_attention_backward_rows_neon_k];
    nk_f32_t query_high[nk_attention_backward_rows_neon_k], query_low[nk_attention_backward_rows_neon_k];
    nk_attention_backward_rows_bf16_neonbfdot_(
        output, output_gradient, log_sum_exp, query_gradient, head_count, depth, output_stride, query_gradient_stride,
        query_offsets[segment_index], key_value_head_index * head_group_size, row_count, first_position, position_count,
        band, block_first, live_rows, key_begin, key_end, score_scale, score_exponent, query_bases, query_rows,
        query_gradient_rows, output_rows, query_high, query_low, &range_begin, &range_end);
    if (range_begin >= range_end) return;
    nk_f32_t *key_gradient_rows = key_gradient + first_gradient, *value_gradient_rows = value_gradient + first_gradient;
    int const finite_rows = nk_attention_backward_finite_bf16_neonbfdot_((nk_u16_t const *)query_rows,
                                                                         2 * plane_values);
    range_begin = key_begin + (range_begin - key_begin) / 2 * 2;
    for (nk_size_t tile_first = range_begin; tile_first < range_end; tile_first += tile_keys) {
        nk_size_t const tile_live = range_end - tile_first < tile_keys ? range_end - tile_first : tile_keys;
        nk_attention_backward_tile_bf16x8x4_neonbfdot_(
            keys, values, tile_first, tile_live, key_begin, depth, live_rows,
            (nk_u16_t const *)(query_rows + plane_values), output_rows, queries_transposed, gradients_transposed,
            query_pairs, gradient_pairs, log_sum_exp2, row_dots, visible_begin, visible_end, scale, row_scale2,
            product_high, product_low, query_high, query_low, weights, score_gradients, score_gradient_pairs,
            key_gradient_rows, value_gradient_rows, gradient_stride_floats, finite_rows);
    }
    for (nk_size_t row = 0; row < live_rows; row += 4) {
        nk_f32_t *const four_rows[4] = {query_gradient_rows[row], query_gradient_rows[row + 1],
                                        query_gradient_rows[row + 2], query_gradient_rows[row + 3]};
        nk_attention_backward_queries_bf16x8x4_neonbfdot_(key_pairs, score_gradient_pairs, key_begin,
                                                          (range_begin - key_begin) / 2,
                                                          nk_size_divide_round_up_(range_end - key_begin, 2), depth,
                                                          visible_begin, visible_end, finite_keys, row, four_rows);
    }
}

/** Re-lays the @p count BF16 key rows at @p keys, padded to 8, into the key pairs at @p workspace
 *  that dQ reads, and returns whether they hold only finite values. */
NUMKONG_INLINE int nk_attention_backward_panel_neonbfdot_(nk_bf16_t const *keys, nk_size_t count, nk_size_t depth,
                                                          nk_byte_t *workspace) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_attention_backward_key_pairs_bf16_neonbfdot_(keys, 0, count, depth_padded, (nk_u32_t *)workspace);
    return nk_attention_backward_finite_bf16_neonbfdot_((nk_u16_t const *)keys, count * depth_padded);
}

/** Copies the BF16 query rows of the block from @p block_first of a task's (head, row) grid of
 *  @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token, into
 *  @p query_rows padded with zeros to 8. */
NUMKONG_INLINE void nk_attention_backward_stage_bf16_neonbfdot_(nk_bf16_t const *queries, nk_size_t query_stride,
                                                                nk_size_t depth, nk_size_t first_token,
                                                                nk_size_t first_head, nk_size_t row_count,
                                                                nk_size_t block_first, nk_size_t grid_rows,
                                                                nk_u16_t *query_rows) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_attention_copy_row_b16_neon_(
            (nk_byte_t const *)queries + token * query_stride + head_index * depth * sizeof(nk_bf16_t),
            query_rows + row * depth_padded, depth, depth_padded);
    }
}

/**
 *  @brief BF16 attention backward with @c BFDOT straight from the NEON-BF16 pack, below its depth
 *      limit, Genoa's pair design at 128 bits.
 *
 *  Per task and 512-key panel, K is re-laid once into key pairs for dQ. Blocks of 16 rows over the
 *  task's heads and rows stage BF16 Q and dO, the latter rounded once, as channel-pair transposes
 *  and row pairs; per key tile of their band they take Sᵀ and dPᵀ, the weights, and dV and dK over
 *  the row pairs, then dQ over the band's key pairs. D = dO · O sums in F32 from the rounded dO.
 */
NUMKONG_INLINE void nk_attention_backward_bf16_neonbfdot_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_stride,
    nk_size_t output_stride, nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale,
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end, nk_byte_t *workspace) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8), rows = nk_attention_backward_rows_neon_k;
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_u16_t *query_rows = nk_attention_backward_query_rows_neonbfdot_(workspace, depth);
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_bf16_t const *keys_plane = (nk_bf16_t const *)(payload_base + payload_offsets[segment_index]) +
                                      key_value_head_index * slot_positions * depth_padded;
        nk_bf16_t const *values_plane = keys_plane + key_value_head_count * slot_positions * depth_padded;
        nk_size_t const position_count = key_lengths[segment_index], first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < position_count; key_begin += nk_attention_panel_neonbfdot_k) {
            nk_size_t const key_end = position_count - key_begin < nk_attention_panel_neonbfdot_k
                                          ? position_count
                                          : key_begin + nk_attention_panel_neonbfdot_k;
            nk_bf16_t const *keys = keys_plane + key_begin * depth_padded,
                            *values = values_plane + key_begin * depth_padded;
            int const finite_keys = nk_attention_backward_panel_neonbfdot_(keys, key_end - key_begin, depth, workspace);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += rows) {
                nk_attention_backward_stage_bf16_neonbfdot_(queries, query_stride, depth, first_token,
                                                            key_value_head_index * head_group_size, row_count,
                                                            block_first, grid_rows, query_rows);
                nk_attention_backward_block_bf16_neonbfdot_(
                    key_value_packed, keys, values, finite_keys, output, output_gradient, log_sum_exp, query_gradient,
                    key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, 0,
                    NUMKONG_NULL, 0, band, task_index, key_begin, key_end, block_first, workspace);
            }
        }
    }
}

/** Rebases the MXFP4 query rows of the block from @p block_first of a task's (head, row) grid
 *  of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token, into
 *  BF16 @p query_rows, each under its own plane base, stored to @p query_bases. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp4_neonbfdot_(nk_mxfp4_cref_t const *queries, nk_size_t query_stride,
                                                                 nk_size_t depth, nk_size_t first_token,
                                                                 nk_size_t first_head, nk_size_t row_count,
                                                                 nk_size_t block_first, nk_size_t grid_rows,
                                                                 nk_u16_t *query_rows, nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 32,
                    query_scales_stride = query_stride * blocks / codes_bytes;
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_codes = (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        for (nk_size_t block = 0; block < blocks; block++) {
            nk_attention_e2m1x32_to_f16x8x4_neon_(row_codes + block * 16, values_f16x8);
            nk_attention_store_block_bf16_neon_(
                values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(row_scales[block], query_bases[row])),
                query_rows + row * depth + block * 32);
        }
    }
}

/**
 *  @brief MXFP4 attention backward with @c BFDOT over the pack's cached rows, at every depth.
 *
 *  Per task, zeroes its gradient rows; per 512-key panel, rebases keys and values into BF16 rows
 *  past the block scratch under their planes' bases, as the forward does, then per block rebases
 *  its query rows into BF16 each under its own base, for the BF16 block with that base and the key
 *  base folded into the row's score multiplier and the value base into dP. The query gradients
 *  take 2 to the key base last, as serial applies it.
 */
NUMKONG_INLINE void nk_attention_backward_mxfp4_neonbfdot_(
    nk_mxfp4_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_byte_t *workspace) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, rows = nk_attention_backward_rows_neon_k;
    nk_u16_t *query_rows = nk_attention_backward_query_rows_neonbfdot_(workspace, depth);
    nk_u16_t *keys = (nk_u16_t *)(workspace + nk_attention_backward_scratch_bf16_neonbfdot_(depth));
    nk_u16_t *values = keys + nk_attention_panel_neonbfdot_k * depth;
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                      key_value_head_index * plane_bytes;
        nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const position_count = key_lengths[segment_index], first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < position_count; key_begin += nk_attention_panel_neonbfdot_k) {
            nk_size_t const key_end = position_count - key_begin < nk_attention_panel_neonbfdot_k
                                          ? position_count
                                          : key_begin + nk_attention_panel_neonbfdot_k;
            nk_attention_widen_rows_mxfp4_neon_(keys_plane + key_begin * row_bytes, row_bytes, key_end - key_begin,
                                                depth, key_base, keys);
            nk_attention_widen_rows_mxfp4_neon_(values_plane + key_begin * row_bytes, row_bytes, key_end - key_begin,
                                                depth, value_base, values);
            int const finite_keys = nk_attention_backward_panel_neonbfdot_((nk_bf16_t const *)keys, key_end - key_begin,
                                                                           depth, workspace);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += rows) {
                nk_attention_backward_stage_mxfp4_neonbfdot_(queries, query_stride, depth, first_token,
                                                             key_value_head_index * head_group_size, row_count,
                                                             block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_bf16_neonbfdot_(
                    key_value_packed, (nk_bf16_t const *)keys, (nk_bf16_t const *)values, finite_keys, output,
                    output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth,
                    query_offsets, output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                    scale * NUMKONG_F32_LOG2E_, key_base, query_bases, value_base, band, task_index, key_begin, key_end,
                    block_first, workspace);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

/** @c nk_attention_backward_stage_mxfp4_neonbfdot_ for MXFP6 E2M3, a byte per code. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp6e2m3_neonbfdot_(nk_mxfp6e2m3_cref_t const *queries,
                                                                     nk_size_t query_stride, nk_size_t depth,
                                                                     nk_size_t first_token, nk_size_t first_head,
                                                                     nk_size_t row_count, nk_size_t block_first,
                                                                     nk_size_t grid_rows, nk_u16_t *query_rows,
                                                                     nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_codes = (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        for (nk_size_t block = 0; block < blocks; block++) {
            nk_attention_e2m3x32_to_f16x8x4_neon_(row_codes + block * 32, values_f16x8);
            nk_attention_store_block_bf16_neon_(
                values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(row_scales[block], query_bases[row])),
                query_rows + row * depth + block * 32);
        }
    }
}

/** @c nk_attention_backward_mxfp4_neonbfdot_ for MXFP6 E2M3, cached a byte per code. */
NUMKONG_INLINE void nk_attention_backward_mxfp6e2m3_neonbfdot_(
    nk_mxfp6e2m3_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_byte_t *workspace) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, rows = nk_attention_backward_rows_neon_k;
    nk_u16_t *query_rows = nk_attention_backward_query_rows_neonbfdot_(workspace, depth);
    nk_u16_t *keys = (nk_u16_t *)(workspace + nk_attention_backward_scratch_bf16_neonbfdot_(depth));
    nk_u16_t *values = keys + nk_attention_panel_neonbfdot_k * depth;
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                      key_value_head_index * plane_bytes;
        nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const position_count = key_lengths[segment_index], first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < position_count; key_begin += nk_attention_panel_neonbfdot_k) {
            nk_size_t const key_end = position_count - key_begin < nk_attention_panel_neonbfdot_k
                                          ? position_count
                                          : key_begin + nk_attention_panel_neonbfdot_k;
            nk_attention_widen_rows_mxfp6e2m3_neon_(keys_plane + key_begin * row_bytes, row_bytes, key_end - key_begin,
                                                    depth, key_base, keys);
            nk_attention_widen_rows_mxfp6e2m3_neon_(values_plane + key_begin * row_bytes, row_bytes,
                                                    key_end - key_begin, depth, value_base, values);
            int const finite_keys = nk_attention_backward_panel_neonbfdot_((nk_bf16_t const *)keys, key_end - key_begin,
                                                                           depth, workspace);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += rows) {
                nk_attention_backward_stage_mxfp6e2m3_neonbfdot_(queries, query_stride, depth, first_token,
                                                                 key_value_head_index * head_group_size, row_count,
                                                                 block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_bf16_neonbfdot_(
                    key_value_packed, (nk_bf16_t const *)keys, (nk_bf16_t const *)values, finite_keys, output,
                    output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth,
                    query_offsets, output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                    scale * NUMKONG_F32_LOG2E_, key_base, query_bases, value_base, band, task_index, key_begin, key_end,
                    block_first, workspace);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

/** @c nk_attention_backward_stage_mxfp4_neonbfdot_ for MXFP6 E3M2, a byte per code. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp6e3m2_neonbfdot_(nk_mxfp6e3m2_cref_t const *queries,
                                                                     nk_size_t query_stride, nk_size_t depth,
                                                                     nk_size_t first_token, nk_size_t first_head,
                                                                     nk_size_t row_count, nk_size_t block_first,
                                                                     nk_size_t grid_rows, nk_u16_t *query_rows,
                                                                     nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_codes = (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        for (nk_size_t block = 0; block < blocks; block++) {
            nk_attention_e3m2x32_to_f16x8x4_neon_(row_codes + block * 32, values_f16x8);
            nk_attention_store_block_bf16_neon_(
                values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(row_scales[block], query_bases[row])),
                query_rows + row * depth + block * 32);
        }
    }
}

/** @c nk_attention_backward_mxfp4_neonbfdot_ for MXFP6 E3M2, cached a byte per code. */
NUMKONG_INLINE void nk_attention_backward_mxfp6e3m2_neonbfdot_(
    nk_mxfp6e3m2_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_byte_t *workspace) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, rows = nk_attention_backward_rows_neon_k;
    nk_u16_t *query_rows = nk_attention_backward_query_rows_neonbfdot_(workspace, depth);
    nk_u16_t *keys = (nk_u16_t *)(workspace + nk_attention_backward_scratch_bf16_neonbfdot_(depth));
    nk_u16_t *values = keys + nk_attention_panel_neonbfdot_k * depth;
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                      key_value_head_index * plane_bytes;
        nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const position_count = key_lengths[segment_index], first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < position_count; key_begin += nk_attention_panel_neonbfdot_k) {
            nk_size_t const key_end = position_count - key_begin < nk_attention_panel_neonbfdot_k
                                          ? position_count
                                          : key_begin + nk_attention_panel_neonbfdot_k;
            nk_attention_widen_rows_mxfp6e3m2_neon_(keys_plane + key_begin * row_bytes, row_bytes, key_end - key_begin,
                                                    depth, key_base, keys);
            nk_attention_widen_rows_mxfp6e3m2_neon_(values_plane + key_begin * row_bytes, row_bytes,
                                                    key_end - key_begin, depth, value_base, values);
            int const finite_keys = nk_attention_backward_panel_neonbfdot_((nk_bf16_t const *)keys, key_end - key_begin,
                                                                           depth, workspace);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += rows) {
                nk_attention_backward_stage_mxfp6e3m2_neonbfdot_(queries, query_stride, depth, first_token,
                                                                 key_value_head_index * head_group_size, row_count,
                                                                 block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_bf16_neonbfdot_(
                    key_value_packed, (nk_bf16_t const *)keys, (nk_bf16_t const *)values, finite_keys, output,
                    output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth,
                    query_offsets, output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                    scale * NUMKONG_F32_LOG2E_, key_base, query_bases, value_base, band, task_index, key_begin, key_end,
                    block_first, workspace);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

/** @c nk_attention_backward_stage_mxfp4_neonbfdot_ for MXFP8 E4M3, a byte per code. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp8e4m3_neonbfdot_(nk_mxfp8e4m3_cref_t const *queries,
                                                                     nk_size_t query_stride, nk_size_t depth,
                                                                     nk_size_t first_token, nk_size_t first_head,
                                                                     nk_size_t row_count, nk_size_t block_first,
                                                                     nk_size_t grid_rows, nk_u16_t *query_rows,
                                                                     nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_codes = (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        for (nk_size_t block = 0; block < blocks; block++) {
            nk_attention_e4m3x32_to_f16x8x4_neon_(row_codes + block * 32, values_f16x8);
            nk_attention_store_block_bf16_neon_(
                values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(row_scales[block], query_bases[row])),
                query_rows + row * depth + block * 32);
        }
    }
}

/** @c nk_attention_backward_mxfp4_neonbfdot_ for MXFP8 E4M3, cached a byte per code. */
NUMKONG_INLINE void nk_attention_backward_mxfp8e4m3_neonbfdot_(
    nk_mxfp8e4m3_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_byte_t *workspace) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, rows = nk_attention_backward_rows_neon_k;
    nk_u16_t *query_rows = nk_attention_backward_query_rows_neonbfdot_(workspace, depth);
    nk_u16_t *keys = (nk_u16_t *)(workspace + nk_attention_backward_scratch_bf16_neonbfdot_(depth));
    nk_u16_t *values = keys + nk_attention_panel_neonbfdot_k * depth;
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                      key_value_head_index * plane_bytes;
        nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const position_count = key_lengths[segment_index], first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < position_count; key_begin += nk_attention_panel_neonbfdot_k) {
            nk_size_t const key_end = position_count - key_begin < nk_attention_panel_neonbfdot_k
                                          ? position_count
                                          : key_begin + nk_attention_panel_neonbfdot_k;
            nk_attention_widen_rows_mxfp8e4m3_neon_(keys_plane + key_begin * row_bytes, row_bytes, key_end - key_begin,
                                                    depth, key_base, keys);
            nk_attention_widen_rows_mxfp8e4m3_neon_(values_plane + key_begin * row_bytes, row_bytes,
                                                    key_end - key_begin, depth, value_base, values);
            int const finite_keys = nk_attention_backward_panel_neonbfdot_((nk_bf16_t const *)keys, key_end - key_begin,
                                                                           depth, workspace);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += rows) {
                nk_attention_backward_stage_mxfp8e4m3_neonbfdot_(queries, query_stride, depth, first_token,
                                                                 key_value_head_index * head_group_size, row_count,
                                                                 block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_bf16_neonbfdot_(
                    key_value_packed, (nk_bf16_t const *)keys, (nk_bf16_t const *)values, finite_keys, output,
                    output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth,
                    query_offsets, output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                    scale * NUMKONG_F32_LOG2E_, key_base, query_bases, value_base, band, task_index, key_begin, key_end,
                    block_first, workspace);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

/** @c nk_attention_backward_stage_mxfp4_neonbfdot_ for MXFP8 E5M2, a byte per code. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp8e5m2_neonbfdot_(nk_mxfp8e5m2_cref_t const *queries,
                                                                     nk_size_t query_stride, nk_size_t depth,
                                                                     nk_size_t first_token, nk_size_t first_head,
                                                                     nk_size_t row_count, nk_size_t block_first,
                                                                     nk_size_t grid_rows, nk_u16_t *query_rows,
                                                                     nk_i32_t *query_bases) {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    float16x8_t values_f16x8[4];
    for (nk_size_t row = 0; row < nk_attention_backward_rows_neon_k && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_codes = (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        for (nk_size_t block = 0; block < blocks; block++) {
            nk_attention_e5m2x32_to_f16x8x4_neon_(row_codes + block * 32, values_f16x8);
            nk_attention_store_block_bf16_neon_(
                values_f16x8, vdupq_n_f32(nk_attention_rebased_scale_serial_(row_scales[block], query_bases[row])),
                query_rows + row * depth + block * 32);
        }
    }
}

/** @c nk_attention_backward_mxfp4_neonbfdot_ for MXFP8 E5M2, cached a byte per code. */
NUMKONG_INLINE void nk_attention_backward_mxfp8e5m2_neonbfdot_(
    nk_mxfp8e5m2_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_byte_t *workspace) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, row_bytes,
                                                                                 key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count, rows = nk_attention_backward_rows_neon_k;
    nk_u16_t *query_rows = nk_attention_backward_query_rows_neonbfdot_(workspace, depth);
    nk_u16_t *keys = (nk_u16_t *)(workspace + nk_attention_backward_scratch_bf16_neonbfdot_(depth));
    nk_u16_t *values = keys + nk_attention_panel_neonbfdot_k * depth;
    nk_i32_t query_bases[nk_attention_backward_rows_neon_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_byte_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                      key_value_head_index * plane_bytes;
        nk_byte_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const position_count = key_lengths[segment_index], first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_neon_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                         depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                         task_index);
        for (nk_size_t key_begin = 0; key_begin < position_count; key_begin += nk_attention_panel_neonbfdot_k) {
            nk_size_t const key_end = position_count - key_begin < nk_attention_panel_neonbfdot_k
                                          ? position_count
                                          : key_begin + nk_attention_panel_neonbfdot_k;
            nk_attention_widen_rows_mxfp8e5m2_neon_(keys_plane + key_begin * row_bytes, row_bytes, key_end - key_begin,
                                                    depth, key_base, keys);
            nk_attention_widen_rows_mxfp8e5m2_neon_(values_plane + key_begin * row_bytes, row_bytes,
                                                    key_end - key_begin, depth, value_base, values);
            int const finite_keys = nk_attention_backward_panel_neonbfdot_((nk_bf16_t const *)keys, key_end - key_begin,
                                                                           depth, workspace);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += rows) {
                nk_attention_backward_stage_mxfp8e5m2_neonbfdot_(queries, query_stride, depth, first_token,
                                                                 key_value_head_index * head_group_size, row_count,
                                                                 block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_bf16_neonbfdot_(
                    key_value_packed, (nk_bf16_t const *)keys, (nk_bf16_t const *)values, finite_keys, output,
                    output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth,
                    query_offsets, output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                    scale * NUMKONG_F32_LOG2E_, key_base, query_bases, value_base, band, task_index, key_begin, key_end,
                    block_first, workspace);
            }
        }
        nk_attention_backward_rebase_queries_neon_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                   query_gradient_stride, task_index, key_base);
    }
}

#if NUMKONG_TARGET_NEONBFDOT
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Planes keep the raw BF16 encoding, past the NEON depths in serial F32
    bytes = depth > nk_attention_max_depth_neonbfdot_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_bf16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_neonbfdot(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k) {
        nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_neonbfdot_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, padded_row_bytes, nk_cap_neonbfdot_k);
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
        nk_size_t const row_bytes = depth * sizeof(nk_bf16_t);
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            char const *keys_row = (char const *)keys + (position_first + position_idx) * key_stride +
                                   key_value_head_idx * row_bytes;
            char const *values_row = (char const *)values + (position_first + position_idx) * value_stride +
                                     key_value_head_idx * row_bytes;
            char *keys_destination = keys_plane + position_idx * padded_row_bytes;
            char *values_destination = values_plane + position_idx * padded_row_bytes;
            nk_size_t byte_idx = 0;
            for (; byte_idx + 16 <= row_bytes; byte_idx += 16)
                vst1q_u8((uint8_t *)(keys_destination + byte_idx), vld1q_u8((uint8_t const *)(keys_row + byte_idx)));
            for (; byte_idx < row_bytes; byte_idx++) keys_destination[byte_idx] = keys_row[byte_idx];
            for (; byte_idx < padded_row_bytes; byte_idx++) keys_destination[byte_idx] = 0;
            for (byte_idx = 0; byte_idx + 16 <= row_bytes; byte_idx += 16)
                vst1q_u8((uint8_t *)(values_destination + byte_idx),
                         vld1q_u8((uint8_t const *)(values_row + byte_idx)));
            for (; byte_idx < row_bytes; byte_idx++) values_destination[byte_idx] = values_row[byte_idx];
            for (; byte_idx < padded_row_bytes; byte_idx++) values_destination[byte_idx] = 0;
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_bf16_t const *keys, nk_size_t key_stride,
                                                           nk_bf16_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_append_bf16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_bf16_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_neonbfdot(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonbfdot_k) {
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
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t query_row[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neonbfdot_k];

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
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_u16_t const *query_source = (nk_u16_t const *)((char const *)queries +
                                                                  (query_first + row_idx) * query_stride) +
                                               head_idx * depth;
                nk_size_t channel_idx = 0;
                for (; channel_idx < depth; channel_idx++) query_row[channel_idx] = query_source[channel_idx];
                for (; channel_idx < depth_padded; channel_idx++) query_row[channel_idx] = 0;
                for (channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                    vst1q_f32(output_row + channel_idx, vdupq_n_f32(0.0f));
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;

                nk_attention_row_bf16_neonbfdot_(
                    query_row, (nk_byte_t const *)keys_plane, (nk_byte_t const *)values_plane, key_begin, key_end,
                    depth_padded, plane_row_bytes, scale2, scores, output_row, &running_max2, &running_sum);
                nk_attention_interleave_row_neonbfdot_(output_row, depth_padded);
                nk_f32_t const inverse_sum = running_sum > 0 ? 1 / running_sum : 0.0f;
                float32x4_t const inverse_sum_f32x4 = vdupq_n_f32(inverse_sum);
                nk_size_t const token = query_first + row_idx;
                nk_f32_t *destination = output + token * output_stride_floats + head_idx * depth;
                for (channel_idx = 0; channel_idx + 4 <= depth; channel_idx += 4)
                    vst1q_f32(destination + channel_idx,
                              vmulq_f32(vld1q_f32(output_row + channel_idx), inverse_sum_f32x4));
                for (; channel_idx < depth; channel_idx++)
                    destination[channel_idx] = output_row[channel_idx] * inverse_sum;
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_neonbfdot_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth <= nk_attention_max_depth_neonbfdot_k)
        nk_attention_backward_bf16_neonbfdot_(
            queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient,
            value_gradient, head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride,
            key_value_gradient_stride, scale, band, tasks_begin, tasks_end, (nk_byte_t *)workspace);
    else
        nk_attention_backward_bf16_neon_(queries, key_value_packed, output, output_gradient, log_sum_exp,
                                         query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets,
                                         query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
                                         scale, band, tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_neonbfdot_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth / 2) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_neonbfdot(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                  nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp4_cref_t const *keys, nk_size_t key_stride, nk_mxfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    nk_attention_pack_mxfp4_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                    key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                    nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                            nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                            void *key_value_packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_neonbfdot(nk_size_t head_count,
                                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                                      nk_size_t query_token_count,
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
NUMKONG_INLINE void nk_attention_group_mxfp4_neonbfdot_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t query_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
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
        rebased_scale2, rebased_scores, &rebased, query_rows, output_rows, running_max2, running_sum, key_begins,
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
            nk_attention_tile_mxfp4_neonbfdot_(
                query_rows[group_row], query_row_codes[group_row], query_row_scales[group_row],
                rebased_scores[group_row], rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile,
                values_tile, tile_start, tile_length, key_begins[group_row], key_ends[group_row], key_exponent,
                value_exponent, depth, row_bytes, scores, output_rows[group_row], &running_max2[group_row],
                &running_sum[group_row]);
    }
    // BF16 value tiles left each row's channels in BFMLAL's even-odd order
    if (value_exponent != nk_attention_raw_plane_k)
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_interleave_row_neonbfdot_(output_rows[group_row], depth);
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonbfdot_k) {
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
                nk_attention_group_mxfp4_neonbfdot_(query_codes, query_scales, query_stride, query_scales_stride,
                                                    head_count, depth, row_tokens, row_heads, group_rows, keys_plane,
                                                    values_plane, row_bytes, key_exponent, value_exponent, scale2, band,
                                                    first_position - (nk_i64_t)query_first, position_count, output,
                                                    output_stride_floats, log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp4_neonbfdot_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_byte_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_neonbfdot(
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
                                        tasks_end, nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp6e2m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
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
NUMKONG_INLINE void nk_attention_group_mxfp6e2m3_neonbfdot_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t query_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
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
        rebased_scale2, rebased_scores, &rebased, query_rows, output_rows, running_max2, running_sum, key_begins,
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
            nk_attention_tile_mxfp6e2m3_neonbfdot_(
                query_rows[group_row], query_row_codes[group_row], query_row_scales[group_row],
                rebased_scores[group_row], rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile,
                values_tile, tile_start, tile_length, key_begins[group_row], key_ends[group_row], key_exponent,
                value_exponent, depth, row_bytes, scores, output_rows[group_row], &running_max2[group_row],
                &running_sum[group_row]);
    }
    // BF16 value tiles left each row's channels in BFMLAL's even-odd order
    if (value_exponent != nk_attention_raw_plane_k)
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_interleave_row_neonbfdot_(output_rows[group_row], depth);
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonbfdot_k) {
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
                nk_attention_group_mxfp6e2m3_neonbfdot_(
                    query_codes, query_scales, query_stride, query_scales_stride, head_count, depth, row_tokens,
                    row_heads, group_rows, keys_plane, values_plane, row_bytes, key_exponent, value_exponent, scale2,
                    band, first_position - (nk_i64_t)query_first, position_count, output, output_stride_floats,
                    log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp6e2m3_neonbfdot_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_byte_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_neonbfdot(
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
                                        tasks_end, nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp6e3m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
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
NUMKONG_INLINE void nk_attention_group_mxfp6e3m2_neonbfdot_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t query_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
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
        rebased_scale2, rebased_scores, &rebased, query_rows, output_rows, running_max2, running_sum, key_begins,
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
            nk_attention_tile_mxfp6e3m2_neonbfdot_(
                query_rows[group_row], query_row_codes[group_row], query_row_scales[group_row],
                rebased_scores[group_row], rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile,
                values_tile, tile_start, tile_length, key_begins[group_row], key_ends[group_row], key_exponent,
                value_exponent, depth, row_bytes, scores, output_rows[group_row], &running_max2[group_row],
                &running_sum[group_row]);
    }
    // BF16 value tiles left each row's channels in BFMLAL's even-odd order
    if (value_exponent != nk_attention_raw_plane_k)
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_interleave_row_neonbfdot_(output_rows[group_row], depth);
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonbfdot_k) {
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
                nk_attention_group_mxfp6e3m2_neonbfdot_(
                    query_codes, query_scales, query_stride, query_scales_stride, head_count, depth, row_tokens,
                    row_heads, group_rows, keys_plane, values_plane, row_bytes, key_exponent, value_exponent, scale2,
                    band, first_position - (nk_i64_t)query_first, position_count, output, output_stride_floats,
                    log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp6e3m2_neonbfdot_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_byte_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_neonbfdot(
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
                                        tasks_end, nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp8e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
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
NUMKONG_INLINE void nk_attention_group_mxfp8e4m3_neonbfdot_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t query_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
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
        rebased_scale2, rebased_scores, &rebased, query_rows, output_rows, running_max2, running_sum, key_begins,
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
            nk_attention_tile_mxfp8e4m3_neonbfdot_(
                query_rows[group_row], query_row_codes[group_row], query_row_scales[group_row],
                rebased_scores[group_row], rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile,
                values_tile, tile_start, tile_length, key_begins[group_row], key_ends[group_row], key_exponent,
                value_exponent, depth, row_bytes, scores, output_rows[group_row], &running_max2[group_row],
                &running_sum[group_row]);
    }
    // BF16 value tiles left each row's channels in BFMLAL's even-odd order
    if (value_exponent != nk_attention_raw_plane_k)
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_interleave_row_neonbfdot_(output_rows[group_row], depth);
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonbfdot_k) {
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
                nk_attention_group_mxfp8e4m3_neonbfdot_(
                    query_codes, query_scales, query_stride, query_scales_stride, head_count, depth, row_tokens,
                    row_heads, group_rows, keys_plane, values_plane, row_bytes, key_exponent, value_exponent, scale2,
                    band, first_position - (nk_i64_t)query_first, position_count, output, output_stride_floats,
                    log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp8e4m3_neonbfdot_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_byte_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                      nk_u32_t const **key_lengths,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_neonbfdot(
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
                                        tasks_end, nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp8e5m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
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
NUMKONG_INLINE void nk_attention_group_mxfp8e5m2_neonbfdot_(
    nk_u8_t const *query_codes, nk_u8_t const *query_scales, nk_size_t query_stride, nk_size_t query_scales_stride,
    nk_size_t head_count, nk_size_t depth, nk_size_t const *row_tokens, nk_size_t const *row_heads,
    nk_size_t group_rows, nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t row_bytes,
    nk_i8_t key_exponent, nk_i8_t value_exponent, nk_f32_t scale2, nk_diagonal_band_t band, nk_i64_t position_offset,
    nk_size_t position_count, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const tile_capacity = nk_attention_mx_tile_neon_k;
    // The rebased query rows, then each tile's keys and values widened to BF16 once for every row
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t query_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_rows[nk_attention_mx_rows_neon_k][nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t keys_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_u16_t values_tile[nk_attention_mx_tile_neon_k * nk_attention_max_depth_neonbfdot_k];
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
        rebased_scale2, rebased_scores, &rebased, query_rows, output_rows, running_max2, running_sum, key_begins,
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
            nk_attention_tile_mxfp8e5m2_neonbfdot_(
                query_rows[group_row], query_row_codes[group_row], query_row_scales[group_row],
                rebased_scores[group_row], rebased_scale2[group_row], scale2, keys_rows, values_rows, keys_tile,
                values_tile, tile_start, tile_length, key_begins[group_row], key_ends[group_row], key_exponent,
                value_exponent, depth, row_bytes, scores, output_rows[group_row], &running_max2[group_row],
                &running_sum[group_row]);
    }
    // BF16 value tiles left each row's channels in BFMLAL's even-odd order
    if (value_exponent != nk_attention_raw_plane_k)
        for (nk_size_t group_row = 0; group_row < group_rows; group_row++)
            nk_attention_interleave_row_neonbfdot_(output_rows[group_row], depth);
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_neonbfdot_k) {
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
                nk_attention_group_mxfp8e5m2_neonbfdot_(
                    query_codes, query_scales, query_stride, query_scales_stride, head_count, depth, row_tokens,
                    row_heads, group_rows, keys_plane, values_plane, row_bytes, key_exponent, value_exponent, scale2,
                    band, first_position - (nk_i64_t)query_first, position_count, output, output_stride_floats,
                    log_sum_exp);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_neonbfdot_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_mx_neonbfdot_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp8e5m2_neonbfdot_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_byte_t *)workspace);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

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

#endif // NUMKONG_ATTENTION_NEONBFDOT_H
