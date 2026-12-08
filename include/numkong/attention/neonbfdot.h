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

#include <arm_neon.h>

#include "numkong/types.h"
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`, `nk_attention_pack_directory_serial_`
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

/** Folds keys @p key_begin up to @p key_end of an MXFP4 plane pair into @p output_row a panel at a
 *  time: scores, the online softmax over @p running_max2 and @p running_sum, then the values. */
NUMKONG_INLINE void nk_attention_panels_mxfp4_neonbfdot_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_u16_t const *query_row, nk_f32_t *rebased,
    nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end,
    nk_i8_t key_exponent, nk_i8_t value_exponent, int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2,
    nk_size_t depth, nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2,
    nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neonbfdot_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, keys_rows, panel_length, depth, row_bytes);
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

/** @c nk_attention_panels_mxfp4_neonbfdot_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_panels_mxfp6e2m3_neonbfdot_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_u16_t const *query_row, nk_f32_t *rebased,
    nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end,
    nk_i8_t key_exponent, nk_i8_t value_exponent, int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2,
    nk_size_t depth, nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2,
    nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neonbfdot_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, keys_rows, panel_length, depth, row_bytes);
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

/** @c nk_attention_panels_mxfp4_neonbfdot_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_panels_mxfp6e3m2_neonbfdot_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_u16_t const *query_row, nk_f32_t *rebased,
    nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end,
    nk_i8_t key_exponent, nk_i8_t value_exponent, int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2,
    nk_size_t depth, nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2,
    nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neonbfdot_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, keys_rows, panel_length, depth, row_bytes);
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

/** @c nk_attention_panels_mxfp4_neonbfdot_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_panels_mxfp8e4m3_neonbfdot_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_u16_t const *query_row, nk_f32_t *rebased,
    nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end,
    nk_i8_t key_exponent, nk_i8_t value_exponent, int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2,
    nk_size_t depth, nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2,
    nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neonbfdot_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, keys_rows, panel_length, depth, row_bytes);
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

/** @c nk_attention_panels_mxfp4_neonbfdot_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_panels_mxfp8e5m2_neonbfdot_(
    nk_u8_t const *query_row_codes, nk_u8_t const *query_row_scales, nk_u16_t const *query_row, nk_f32_t *rebased,
    nk_byte_t const *keys_plane, nk_byte_t const *values_plane, nk_size_t key_begin, nk_size_t key_end,
    nk_i8_t key_exponent, nk_i8_t value_exponent, int rebased_scores, nk_f32_t rebased_scale2, nk_f32_t scale2,
    nk_size_t depth, nk_size_t row_bytes, nk_f32_t *scores, nk_f32_t *output_row, nk_f32_t *running_max2,
    nk_f32_t *running_sum) {
    nk_size_t const panel_width = nk_attention_panel_neonbfdot_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_byte_t const *keys_rows = keys_plane + panel_start * row_bytes;
        nk_byte_t const *values_rows = values_plane + panel_start * row_bytes;
        if (rebased_scores)
            nk_attention_scores_panel_bf16_neonbfdot_(query_row, scores, keys_rows, panel_length, depth, row_bytes);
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

#if NUMKONG_TARGET_NEONBFDOT
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    // Planes keep the raw BF16 encoding, past the NEON depths in serial F32
    *bytes = depth > nk_attention_max_depth_neonbfdot_k
                 ? nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   depth * sizeof(nk_f32_t))
                 : nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                                   nk_size_round_up_to_multiple_(depth, 8) * sizeof(nk_bf16_t));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_neonbfdot(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k) {
        nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_neonbfdot_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, padded_row_bytes, nk_cap_neonbfdot_k);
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
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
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
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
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
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_serial_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_neonbfdot_k;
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

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);

                    nk_size_t position_idx = 0;
                    float32x4_t const scale2_f32x4 = vdupq_n_f32(scale2); // folded into the score store
                    float32x4_t max_f32x4 = vdupq_n_f32(NUMKONG_F32_MIN);
                    // Four KV rows in flight, each query load feeding eight widening FMAs.
                    for (; position_idx + 4 <= panel_length; position_idx += 4) {
                        char const *keys_row0 = keys_plane + (panel_start + position_idx + 0) * plane_row_bytes;
                        char const *keys_row1 = keys_plane + (panel_start + position_idx + 1) * plane_row_bytes;
                        char const *keys_row2 = keys_plane + (panel_start + position_idx + 2) * plane_row_bytes;
                        char const *keys_row3 = keys_plane + (panel_start + position_idx + 3) * plane_row_bytes;
                        float32x4_t sum0_f32x4 = vdupq_n_f32(0.0f), sum1_f32x4 = vdupq_n_f32(0.0f);
                        float32x4_t sum2_f32x4 = vdupq_n_f32(0.0f), sum3_f32x4 = vdupq_n_f32(0.0f);
                        for (channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
                            bfloat16x8_t const query_bf16x8 = vreinterpretq_bf16_u16(
                                vld1q_u16(query_row + channel_idx));
                            nk_size_t const chunk_bytes = channel_idx * sizeof(nk_bf16_t);
                            bfloat16x8_t const keys0_bf16x8 = vreinterpretq_bf16_u16(
                                vld1q_u16((nk_u16_t const *)(keys_row0 + chunk_bytes)));
                            bfloat16x8_t const keys1_bf16x8 = vreinterpretq_bf16_u16(
                                vld1q_u16((nk_u16_t const *)(keys_row1 + chunk_bytes)));
                            bfloat16x8_t const keys2_bf16x8 = vreinterpretq_bf16_u16(
                                vld1q_u16((nk_u16_t const *)(keys_row2 + chunk_bytes)));
                            bfloat16x8_t const keys3_bf16x8 = vreinterpretq_bf16_u16(
                                vld1q_u16((nk_u16_t const *)(keys_row3 + chunk_bytes)));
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
                        float32x4_t const sums_f32x4 = vpaddq_f32(vpaddq_f32(sum0_f32x4, sum1_f32x4),
                                                                  vpaddq_f32(sum2_f32x4, sum3_f32x4));
                        float32x4_t const scores2_f32x4 = vmulq_f32(sums_f32x4, scale2_f32x4);
                        max_f32x4 = vmaxq_f32(max_f32x4, scores2_f32x4);
                        vst1q_f32(scores + position_idx, scores2_f32x4);
                    }
                    nk_f32_t panel_max2 = vmaxvq_f32(max_f32x4);
                    for (; position_idx < panel_length; position_idx++) {
                        char const *keys_row = keys_plane + (panel_start + position_idx) * plane_row_bytes;
                        float32x4_t sum_f32x4 = vdupq_n_f32(0.0f);
                        for (channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
                            bfloat16x8_t const query_bf16x8 = vreinterpretq_bf16_u16(
                                vld1q_u16(query_row + channel_idx));
                            bfloat16x8_t const keys_bf16x8 = vreinterpretq_bf16_u16(
                                vld1q_u16((nk_u16_t const *)(keys_row + channel_idx * sizeof(nk_bf16_t))));
                            sum_f32x4 = vbfmlaltq_f32(vbfmlalbq_f32(sum_f32x4, query_bf16x8, keys_bf16x8), query_bf16x8,
                                                      keys_bf16x8);
                        }
                        scores[position_idx] = vaddvq_f32(sum_f32x4) * scale2;
                        if (scores[position_idx] > panel_max2) panel_max2 = scores[position_idx];
                    }

                    nk_f32_t const new_max2 = running_max2 > panel_max2 ? running_max2 : panel_max2;
                    nk_f32_t const correction = vgetq_lane_f32(
                        nk_exp2_f32x4_neon_(vdupq_n_f32(running_max2 - new_max2)), 0);
                    running_max2 = new_max2;

                    float32x4_t const new_max2_f32x4 = vdupq_n_f32(new_max2);
                    float32x4_t panel_sum_f32x4 = vdupq_n_f32(0.0f);
                    nk_f32_t panel_sum = 0;
                    for (position_idx = 0; position_idx + 4 <= panel_length; position_idx += 4) {
                        float32x4_t const weight_f32x4 = nk_exp2_f32x4_neon_(
                            vsubq_f32(vld1q_f32(scores + position_idx), new_max2_f32x4));
                        panel_sum_f32x4 = vaddq_f32(panel_sum_f32x4, weight_f32x4);
                        vst1q_f32(scores + position_idx, weight_f32x4);
                    }
                    panel_sum = vaddvq_f32(panel_sum_f32x4);
                    // The scalar tail keeps the family exp2 end-to-end.
                    for (; position_idx < panel_length; position_idx++) {
                        nk_f32_t const weight = nk_f32_exp2_serial_(scores[position_idx] - new_max2);
                        scores[position_idx] = weight;
                        panel_sum += weight;
                    }
                    running_sum = running_sum * correction + panel_sum;

                    float32x4_t const correction_f32x4 = vdupq_n_f32(correction);
                    for (channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                        vst1q_f32(output_row + channel_idx,
                                  vmulq_f32(vld1q_f32(output_row + channel_idx), correction_f32x4));
                    for (position_idx = 0; position_idx < panel_length; position_idx++) {
                        float32x4_t const weight_f32x4 = vdupq_n_f32(scores[position_idx]);
                        char const *values_row = values_plane + (panel_start + position_idx) * plane_row_bytes;
                        for (channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
                            uint16x8_t const values_u16x8 = vld1q_u16(
                                (nk_u16_t const *)(values_row + channel_idx * sizeof(nk_bf16_t)));
                            float32x4_t const values_low_f32x4 = vreinterpretq_f32_u32(
                                vshll_n_u16(vget_low_u16(values_u16x8), 16));
                            float32x4_t const values_high_f32x4 = vreinterpretq_f32_u32(
                                vshll_high_n_u16(values_u16x8, 16));
                            vst1q_f32(output_row + channel_idx,
                                      vfmaq_f32(vld1q_f32(output_row + channel_idx), weight_f32x4, values_low_f32x4));
                            vst1q_f32(output_row + channel_idx + 4, vfmaq_f32(vld1q_f32(output_row + channel_idx + 4),
                                                                              weight_f32x4, values_high_f32x4));
                        }
                    }
                }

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
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neonbfdot_k ? depth * sizeof(nk_f32_t)
                                                                            : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth / 2, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_neonbfdot(void const *key_value_packed,
                                                                  nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                  nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp4_cref_t const *keys, nk_size_t key_stride, nk_mxfp4_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_pack_mxfp4_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                        tasks_end, nk_cap_neonbfdot_k);
    else
        nk_attention_pack_mxfp4_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                      segment_count, key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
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
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_append_mxfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp4_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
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

    nk_align_(64) nk_u16_t query_row[nk_attention_max_depth_neonbfdot_k];
    // The rebased query row before narrowing, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neonbfdot_k];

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
                if (rebased_scores) {
                    nk_attention_rebase_row_mxfp4_neon_(query_row_codes, query_row_scales, depth, query_base, rebased);
                    nk_attention_narrow_bf16_neon_(rebased, query_row, depth);
                }
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp4_neonbfdot_(query_row_codes, query_row_scales, query_row, rebased, keys_plane,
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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neonbfdot_k ? depth * sizeof(nk_f32_t)
                                                                            : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_pack_mxfp6e2m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_neonbfdot_k);
    else
        nk_attention_pack_mxfp6e2m3_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                          segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                          tasks_end, nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_append_mxfp6e2m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp6e2m3_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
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

    nk_align_(64) nk_u16_t query_row[nk_attention_max_depth_neonbfdot_k];
    // The rebased query row before narrowing, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neonbfdot_k];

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
                if (rebased_scores) {
                    nk_attention_rebase_row_mxfp6e2m3_neon_(query_row_codes, query_row_scales, depth, query_base,
                                                            rebased);
                    nk_attention_narrow_bf16_neon_(rebased, query_row, depth);
                }
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp6e2m3_neonbfdot_(query_row_codes, query_row_scales, query_row, rebased,
                                                         keys_plane, values_plane, key_begin, key_end, key_exponent,
                                                         value_exponent, rebased_scores, rebased_scale2, scale2, depth,
                                                         row_bytes, scores, output_row, &running_max2, &running_sum);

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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neonbfdot_k ? depth * sizeof(nk_f32_t)
                                                                            : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_pack_mxfp6e3m2_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_neonbfdot_k);
    else
        nk_attention_pack_mxfp6e3m2_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                          segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                          tasks_end, nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_append_mxfp6e3m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp6e3m2_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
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

    nk_align_(64) nk_u16_t query_row[nk_attention_max_depth_neonbfdot_k];
    // The rebased query row before narrowing, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neonbfdot_k];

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
                if (rebased_scores) {
                    nk_attention_rebase_row_mxfp6e3m2_neon_(query_row_codes, query_row_scales, depth, query_base,
                                                            rebased);
                    nk_attention_narrow_bf16_neon_(rebased, query_row, depth);
                }
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp6e3m2_neonbfdot_(query_row_codes, query_row_scales, query_row, rebased,
                                                         keys_plane, values_plane, key_begin, key_end, key_exponent,
                                                         value_exponent, rebased_scores, rebased_scale2, scale2, depth,
                                                         row_bytes, scores, output_row, &running_max2, &running_sum);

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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neonbfdot_k ? depth * sizeof(nk_f32_t)
                                                                            : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_pack_mxfp8e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_neonbfdot_k);
    else
        nk_attention_pack_mxfp8e4m3_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                          segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                          tasks_end, nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_append_mxfp8e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp8e4m3_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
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

    nk_align_(64) nk_u16_t query_row[nk_attention_max_depth_neonbfdot_k];
    // The rebased query row before narrowing, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neonbfdot_k];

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
                if (rebased_scores) {
                    nk_attention_rebase_row_mxfp8e4m3_neon_(query_row_codes, query_row_scales, depth, query_base,
                                                            rebased);
                    nk_attention_narrow_bf16_neon_(rebased, query_row, depth);
                }
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp8e4m3_neonbfdot_(query_row_codes, query_row_scales, query_row, rebased,
                                                         keys_plane, values_plane, key_begin, key_end, key_exponent,
                                                         value_exponent, rebased_scores, rebased_scale2, scale2, depth,
                                                         row_bytes, scores, output_row, &running_max2, &running_sum);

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

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_neonbfdot(nk_size_t key_value_head_count, nk_size_t depth,
                                                                   nk_size_t token_count, nk_size_t segment_count,
                                                                   nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    // Rebased planes in BF16 and their exponent table, past the NEON depths in serial F32
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_neonbfdot_k ? depth * sizeof(nk_f32_t)
                                                                            : depth * sizeof(nk_bf16_t);
    *bytes = nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1, unit_bytes) +
             nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count) +
             nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, depth, depth / 32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_neonbfdot(void const *key_value_packed,
                                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                      nk_size_t *segments, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_attention_packed_shape_serial_(key_value_packed, key_value_head_count, depth, segments);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_serial_(key_value_head_count, depth, key_offsets,
                                                                      key_lengths, segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_pack_mxfp8e5m2_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_neonbfdot_k);
    else
        nk_attention_pack_mxfp8e5m2_neon_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                          segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                          tasks_end, nk_cap_neonbfdot_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_neonbfdot(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *append_counts, nk_size_t segment_count,
    nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const validation = nk_attention_append_validate_serial_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_neonbfdot_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_neonbfdot_k)
        nk_attention_append_mxfp8e5m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp8e5m2_neon_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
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

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_neonbfdot(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    if (!nk_attention_packed_by_serial_(key_value_packed, nk_cap_neonbfdot_k)) return nk_pack_mismatch_k;
    nk_assert_(query_token_count == nk_attention_query_end_serial_(key_value_packed, query_offsets));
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

    nk_align_(64) nk_u16_t query_row[nk_attention_max_depth_neonbfdot_k];
    // The rebased query row before narrowing, or the widened key row on the exact path
    nk_align_(64) nk_f32_t rebased[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_neonbfdot_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_neonbfdot_k];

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
                if (rebased_scores) {
                    nk_attention_rebase_row_mxfp8e5m2_neon_(query_row_codes, query_row_scales, depth, query_base,
                                                            rebased);
                    nk_attention_narrow_bf16_neon_(rebased, query_row, depth);
                }
                nk_attention_zero_row_neon_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_panels_mxfp8e5m2_neonbfdot_(query_row_codes, query_row_scales, query_row, rebased,
                                                         keys_plane, values_plane, key_begin, key_end, key_exponent,
                                                         value_exponent, rebased_scores, rebased_scale2, scale2, depth,
                                                         row_bytes, scores, output_row, &running_max2, &running_sum);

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
