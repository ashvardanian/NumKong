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

#if NUMKONG_TARGET_NEONBFDOT
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    // Planes keep the raw BF16 encoding, past the NEON depths in serial F32
    *bytes = depth > nk_attention_max_depth_neonbfdot_k
                 ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                            depth * sizeof(nk_f32_t))
                 : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                            nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_bf16_t));
    return nk_success_k;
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
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                               nk_size_t token_count, nk_size_t segment_count,
                                                               nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    *bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth / 2) + depth / 32) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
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
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    *bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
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
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    *bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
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
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    *bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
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
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    // Rows as cached, codes then UE8M0 scale codes, and the plane-exponent table, at every depth
    *bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_success_k;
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
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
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
