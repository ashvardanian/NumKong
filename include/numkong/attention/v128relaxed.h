/**
 *  @file include/numkong/attention/v128relaxed.h
 *  @author Ash Vardanian
 *  @date July 7, 2026
 *  @brief Ragged attention for WASM with Relaxed SIMD.
 *
 *  @sa c/numkong/attention.h
 *
 *  Portable 128-bit backend for WebAssembly engines with the Relaxed SIMD proposal. Storage follows
 *  the <tt>attention/haswell.h</tt> conventions exactly: BF16, E4M3, and I8 stay in their source encoding
 *  at rest — packing is a raw strided-row copy with channels zero-padded to a multiple of 8, done
 *  by <tt>attention/v128.h</tt> — and every value widens to F32 on the fly inside the compute loops
 *  through the <tt>cast/v128.h</tt> and <tt>cast/v128relaxed.h</tt> helpers. Per query row, KV is swept in
 *  512-position panels with an exact online running-max correction; the F32 score row, 2 KB, stays
 *  L1-resident. <tt>depth > 256</tt> packs serial F32 rows, which the forward hands to the serial kernel
 *  and the backward reads in place.
 *
 *  The base-2 exponent is the family's shared degree-7 polynomial, evaluated 4-wide with
 *  @c wasm_f32x4_relaxed_madd after a @c wasm_f32x4_nearest range reduction and the same
 *  denormal-avoiding [−125, 127] clamps as @c nk_f32_exp2_serial_; scalar panel tails call the
 *  serial helper directly to keep the family polynomial end-to-end.
 *
 *  The I8 path keeps QK scores exact in I32: @c wasm_i32x4_relaxed_dot_i8x16_i7x16_add requires a
 *  7-bit second operand, so K is bit-split as k = k₇ − 128 · [k < 0] — the dot runs on the low 7
 *  bits while an I16 pairwise correction — Σq over K-negative lanes, × 128 — is folded into the I32
 *  sum vector before the single horizontal reduce per position. Attention weights quantize to U8 as
 *  serial does, trunc(2^(s₂−m₂) · 255 + 0.5), vectorized 4-wide with a separate multiply and add.
 *  In the PV accumulation @c wasm_f32x4_relaxed_madd adds no rounding: a U8 weight (≤ 255) times an
 *  I8 plane value (|v| ≤ 128) is at most 32640 < 2^24, so every product is exactly representable in
 *  F32, and fusing multiply into add rounds only the sum.
 */
#ifndef NUMKONG_ATTENTION_V128RELAXED_H
#define NUMKONG_ATTENTION_V128RELAXED_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128RELAXED_

#include <wasm_simd128.h> // `v128_t`

#include "numkong/attention/v128.h"   // `nk_attention_load_bf16x4_v128_`
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`
#include "numkong/cast/v128relaxed.h" // `nk_e4m3x4_to_f32x4_v128relaxed_`
#include "numkong/dots/v128relaxed.h" // `nk_dots_transpose_rows_b32_v128relaxed_`, `nk_dots_load_b32x4_v128relaxed_`
#include "numkong/each/v128.h"        // `nk_exp2_u8_i32x4_v128_`
#include "numkong/each/v128relaxed.h" // `nk_exp2_f32x4_v128relaxed_`
#include "numkong/reduce/v128.h"      // `nk_reduce_add_f32x4_v128_`, `nk_reduce_max_f32x4_v128_`

#if defined(__cplusplus)
extern "C" {
#endif

#if NUMKONG_TARGET_V128RELAXED // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

enum {

    /** Query rows of a backward block, two halves of two registers of F32 lanes in every Sᵀ and dPᵀ
     *  tile. */
    nk_attention_backward_rows_v128relaxed_k = 16,

    /** Keys of a backward register tile, two, as an engine may map 128-bit registers onto 16. */
    nk_attention_backward_keys_v128relaxed_k = 2,
};

/** Widens 4 E4M3 plane scalars to F32 inside the hot loops. */
NUMKONG_INLINE v128_t nk_attention_load_e4m3x4_v128relaxed_(void const *plane_chunk) {
    nk_b32_vec_t plane_e4m3_vec;
    plane_e4m3_vec.u32 = *(nk_u32_t const *)plane_chunk;
    return nk_e4m3x4_to_f32x4_v128relaxed_(plane_e4m3_vec).v128;
}

/** Panel max, online correction and exp2 in place for one query row; returns the correction
 *  2^(m_old − m_new) the caller applies to its output row. */
NUMKONG_INLINE nk_f32_t nk_attention_softmax_panel_v128relaxed_(nk_f32_t *scores, nk_size_t panel_length,
                                                                nk_f32_t scale2, nk_f32_t *running_max2,
                                                                nk_f32_t *running_sum) {
    nk_size_t position_idx;
    v128_t const scale2_f32x4 = wasm_f32x4_splat(scale2);
    v128_t max_f32x4 = wasm_f32x4_splat(NUMKONG_F32_MIN);
    for (position_idx = 0; position_idx + 4 <= panel_length; position_idx += 4)
        max_f32x4 = wasm_f32x4_max(max_f32x4, wasm_f32x4_mul(wasm_v128_load(scores + position_idx), scale2_f32x4));
    nk_f32_t panel_max2 = nk_reduce_max_f32x4_v128_(max_f32x4);
    for (; position_idx < panel_length; position_idx++) {
        nk_f32_t const scaled2 = scores[position_idx] * scale2;
        if (scaled2 > panel_max2) panel_max2 = scaled2;
    }
    nk_f32_t const new_max2 = *running_max2 > panel_max2 ? *running_max2 : panel_max2;
    nk_f32_t const correction = wasm_f32x4_extract_lane(
        nk_exp2_f32x4_v128relaxed_(wasm_f32x4_splat(*running_max2 - new_max2)), 0);
    *running_max2 = new_max2;

    v128_t const new_max2_f32x4 = wasm_f32x4_splat(new_max2);
    v128_t panel_sum_f32x4 = wasm_f32x4_splat(0.0f);
    nk_f32_t panel_sum = 0;
    for (position_idx = 0; position_idx + 4 <= panel_length; position_idx += 4) {
        v128_t weight_f32x4 = nk_exp2_f32x4_v128relaxed_(
            wasm_f32x4_sub(wasm_f32x4_mul(wasm_v128_load(scores + position_idx), scale2_f32x4), new_max2_f32x4));
        panel_sum_f32x4 = wasm_f32x4_add(panel_sum_f32x4, weight_f32x4);
        wasm_v128_store(scores + position_idx, weight_f32x4);
    }
    panel_sum = nk_reduce_add_f32x4_v128_(panel_sum_f32x4);
    // The scalar tail keeps the family exp2 end-to-end.
    for (; position_idx < panel_length; position_idx++) {
        nk_f32_t const weight = nk_f32_exp2_serial_(scores[position_idx] * scale2 - new_max2);
        scores[position_idx] = weight;
        panel_sum += weight;
    }
    *running_sum = *running_sum * correction + panel_sum;
    return correction;
}

NUMKONG_INLINE void nk_attention_scale_row_v128relaxed_(nk_f32_t *output_row, nk_size_t depth_padded, nk_f32_t factor) {
    v128_t const factor_f32x4 = wasm_f32x4_splat(factor);
    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
        wasm_v128_store(output_row + channel_idx,
                        wasm_f32x4_mul(wasm_v128_load(output_row + channel_idx), factor_f32x4));
}

/** Writes @p depth channels of @p output_row, scaled by @p inverse_sum, to @p destination. */
NUMKONG_INLINE void nk_attention_store_row_v128relaxed_(nk_f32_t *destination, nk_f32_t const *output_row,
                                                        nk_size_t depth, nk_f32_t inverse_sum) {
    v128_t const inverse_sum_f32x4 = wasm_f32x4_splat(inverse_sum);
    nk_size_t channel_idx = 0;
    for (; channel_idx + 4 <= depth; channel_idx += 4)
        wasm_v128_store(destination + channel_idx,
                        wasm_f32x4_mul(wasm_v128_load(output_row + channel_idx), inverse_sum_f32x4));
    for (; channel_idx < depth; channel_idx++) destination[channel_idx] = output_row[channel_idx] * inverse_sum;
}

/** Widens the BF16 query row to F32 into @p query_row, zero-filling to @p depth_padded. */
NUMKONG_INLINE void nk_attention_widen_bf16_v128relaxed_(char const *query_source, nk_f32_t *query_row, nk_size_t depth,
                                                         nk_size_t depth_padded) {
    nk_size_t channel_idx = 0;
    for (; channel_idx < depth; channel_idx++)
        query_row[channel_idx] = nk_attention_load_bf16_serial_(query_source + channel_idx * sizeof(nk_bf16_t));
    for (; channel_idx < depth_padded; channel_idx++) query_row[channel_idx] = 0.0f;
}

/** Scores of one panel of BF16 keys against the widened query, one KV row at a time. */
NUMKONG_INLINE void nk_attention_scores_panel_bf16_v128relaxed_(nk_f32_t const *query_row, nk_f32_t *scores,
                                                                char const *keys_rows, nk_size_t panel_length,
                                                                nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        char const *keys_row = keys_rows + position_idx * plane_row_bytes;
        v128_t sum0_f32x4 = wasm_f32x4_splat(0.0f), sum1_f32x4 = wasm_f32x4_splat(0.0f);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            nk_size_t const chunk_bytes = channel_idx * sizeof(nk_bf16_t);
            sum0_f32x4 = wasm_f32x4_relaxed_madd(wasm_v128_load(query_row + channel_idx),
                                                 nk_attention_load_bf16x4_v128_(keys_row + chunk_bytes), sum0_f32x4);
            sum1_f32x4 = wasm_f32x4_relaxed_madd(
                wasm_v128_load(query_row + channel_idx + 4),
                nk_attention_load_bf16x4_v128_(keys_row + chunk_bytes + 4 * sizeof(nk_bf16_t)), sum1_f32x4);
        }
        scores[position_idx] = nk_reduce_add_f32x4_v128_(wasm_f32x4_add(sum0_f32x4, sum1_f32x4));
    }
}

/** Adds the panel's weights, each rounded once to BF16, times its BF16 value rows into
 *  @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_bf16_v128relaxed_(nk_f32_t *output_row, nk_f32_t const *scores,
                                                                char const *values_rows, nk_size_t panel_length,
                                                                nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_b128_vec_t weight_vec;
        weight_vec.v128 = wasm_f32x4_splat(scores[position_idx]);
        v128_t const weight_f32x4 = nk_bf16x4_to_f32x4_v128_(nk_f32x4_to_bf16x4_v128_(weight_vec)).v128;
        char const *values_row = values_rows + position_idx * plane_row_bytes;
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            nk_size_t const chunk_bytes = channel_idx * sizeof(nk_bf16_t);
            wasm_v128_store(
                output_row + channel_idx,
                wasm_f32x4_relaxed_madd(weight_f32x4, nk_attention_load_bf16x4_v128_(values_row + chunk_bytes),
                                        wasm_v128_load(output_row + channel_idx)));
            wasm_v128_store(
                output_row + channel_idx + 4,
                wasm_f32x4_relaxed_madd(
                    weight_f32x4, nk_attention_load_bf16x4_v128_(values_row + chunk_bytes + 4 * sizeof(nk_bf16_t)),
                    wasm_v128_load(output_row + channel_idx + 4)));
        }
    }
}

/** BF16 attention core over raw-encoded planes: per query row, panel-flash with an exact online
 *  correction; queries widen once per row, planes widen in-loop. */
NUMKONG_INLINE void nk_attention_packed_bf16_v128relaxed_(                                           //
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                           //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale,  //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) {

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
    nk_size_t const panel_width = nk_attention_panel_v128_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_max_depth_v128_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_v128_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_v128_k];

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
                nk_attention_widen_bf16_v128relaxed_((char const *)queries + (query_first + row_idx) * query_stride +
                                                         head_idx * depth * sizeof(nk_bf16_t),
                                                     query_row, depth, depth_padded);
                for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                    wasm_v128_store(output_row + channel_idx, wasm_f32x4_splat(0.0f));
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_bf16_v128relaxed_(query_row, scores,
                                                                keys_plane + panel_start * plane_row_bytes,
                                                                panel_length, depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_v128relaxed_(scores, panel_length, scale2,
                                                                                        &running_max2, &running_sum);
                    nk_attention_scale_row_v128relaxed_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_bf16_v128relaxed_(output_row, scores,
                                                                values_plane + panel_start * plane_row_bytes,
                                                                panel_length, depth_padded, plane_row_bytes);
                }

                nk_size_t const token = query_first + row_idx;
                nk_attention_store_row_v128relaxed_(output + token * output_stride_floats + head_idx * depth,
                                                    output_row, depth, running_sum > 0 ? 1 / running_sum : 0.0f);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
}

/** Widens the E4M3 query row to F32 into @p query_row, zero-filling to @p depth_padded. */
NUMKONG_INLINE void nk_attention_widen_e4m3_v128relaxed_(char const *query_source, nk_f32_t *query_row, nk_size_t depth,
                                                         nk_size_t depth_padded) {
    nk_size_t channel_idx = 0;
    for (; channel_idx < depth; channel_idx++)
        query_row[channel_idx] = nk_attention_load_e4m3_serial_(query_source + channel_idx * sizeof(nk_e4m3_t));
    for (; channel_idx < depth_padded; channel_idx++) query_row[channel_idx] = 0.0f;
}

/** Scores of one panel of E4M3 keys against the widened query, one KV row at a time. */
NUMKONG_INLINE void nk_attention_scores_panel_e4m3_v128relaxed_(nk_f32_t const *query_row, nk_f32_t *scores,
                                                                char const *keys_rows, nk_size_t panel_length,
                                                                nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        char const *keys_row = keys_rows + position_idx * plane_row_bytes;
        v128_t sum0_f32x4 = wasm_f32x4_splat(0.0f), sum1_f32x4 = wasm_f32x4_splat(0.0f);
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            nk_size_t const chunk_bytes = channel_idx * sizeof(nk_e4m3_t);
            sum0_f32x4 = wasm_f32x4_relaxed_madd(wasm_v128_load(query_row + channel_idx),
                                                 nk_attention_load_e4m3x4_v128relaxed_(keys_row + chunk_bytes),
                                                 sum0_f32x4);
            sum1_f32x4 = wasm_f32x4_relaxed_madd(
                wasm_v128_load(query_row + channel_idx + 4),
                nk_attention_load_e4m3x4_v128relaxed_(keys_row + chunk_bytes + 4 * sizeof(nk_e4m3_t)), sum1_f32x4);
        }
        scores[position_idx] = nk_reduce_add_f32x4_v128_(wasm_f32x4_add(sum0_f32x4, sum1_f32x4));
    }
}

/** Adds the panel's weights, each rounded once to F16, times its E4M3 value rows into
 *  @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_e4m3_v128relaxed_(nk_f32_t *output_row, nk_f32_t const *scores,
                                                                char const *values_rows, nk_size_t panel_length,
                                                                nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_b128_vec_t weight_vec;
        weight_vec.v128 = wasm_f32x4_splat(scores[position_idx]);
        v128_t const weight_f32x4 = nk_f16x4_to_f32x4_v128relaxed_(nk_f32x4_to_f16x4_v128relaxed_(weight_vec)).v128;
        char const *values_row = values_rows + position_idx * plane_row_bytes;
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            nk_size_t const chunk_bytes = channel_idx * sizeof(nk_e4m3_t);
            wasm_v128_store(
                output_row + channel_idx,
                wasm_f32x4_relaxed_madd(weight_f32x4, nk_attention_load_e4m3x4_v128relaxed_(values_row + chunk_bytes),
                                        wasm_v128_load(output_row + channel_idx)));
            wasm_v128_store(output_row + channel_idx + 4,
                            wasm_f32x4_relaxed_madd(
                                weight_f32x4,
                                nk_attention_load_e4m3x4_v128relaxed_(values_row + chunk_bytes + 4 * sizeof(nk_e4m3_t)),
                                wasm_v128_load(output_row + channel_idx + 4)));
        }
    }
}

/** Widens keys @p key_begin up to @p key_end into F32 rows as wide as the pack's. */
NUMKONG_INLINE void nk_attention_unpack_bf16_v128relaxed_(nk_byte_t const *keys_head, nk_byte_t const *values_head,
                                                          nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                          nk_f32_t *keys, nk_f32_t *values) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_bf16_t);
    for (nk_size_t position_index = key_begin; position_index < key_end; position_index++) {
        nk_byte_t const *key_row = keys_head + position_index * row_bytes;
        nk_byte_t const *value_row = values_head + position_index * row_bytes;
        nk_size_t const first_value = (position_index - key_begin) * depth_padded;
        for (nk_size_t channel_index = 0; channel_index < depth_padded; channel_index += 4) {
            wasm_v128_store(keys + first_value + channel_index,
                            nk_attention_load_bf16x4_v128_(key_row + channel_index * sizeof(nk_bf16_t)));
            wasm_v128_store(values + first_value + channel_index,
                            nk_attention_load_bf16x4_v128_(value_row + channel_index * sizeof(nk_bf16_t)));
        }
    }
}

/** Zeroes @p count floats of a gradient row, the tail through a partial store. */
NUMKONG_INLINE void nk_attention_backward_zero_row_v128relaxed_(nk_f32_t *row, nk_size_t count) {
    for (nk_size_t channel = 0; channel < count; channel += 4)
        nk_dots_store_b32x4_v128relaxed_((nk_u32_t *)row + channel, wasm_i32x4_splat(0), count - channel);
}

/** SIMD twin of @c nk_attention_backward_begin_serial_: zeroes the gradient rows of
 *  task @p task_index. */
NUMKONG_INLINE void nk_attention_backward_zero_v128relaxed_(void const *key_value_packed, nk_f32_t *query_gradient,
                                                            nk_f32_t *key_gradient, nk_f32_t *value_gradient,
                                                            nk_size_t head_count, nk_size_t depth,
                                                            nk_u32_t const *query_offsets,
                                                            nk_size_t query_gradient_stride,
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
        nk_attention_backward_zero_row_v128relaxed_(
            key_gradient + first_gradient + position_index * gradient_stride_floats, depth);
        nk_attention_backward_zero_row_v128relaxed_(
            value_gradient + first_gradient + position_index * gradient_stride_floats, depth);
    }
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    for (nk_size_t token = query_offsets[segment_index]; token < query_offsets[segment_index + 1]; token++)
        nk_attention_backward_zero_row_v128relaxed_(
            query_gradient + token * query_gradient_stride_floats + key_value_head_index * head_group_size * depth,
            head_group_size * depth);
}

/** F32 scratch values of one backward block at @p depth channels padded to 8: Qᵀ, dOᵀ, Q and dO
 *  rows, the weights of one key tile, the score gradients of a panel, and four per-row values. */
NUMKONG_INLINE nk_size_t nk_attention_backward_scratch_f32_v128relaxed_(nk_size_t depth) {
    return (4 * nk_size_round_up_to_multiple_(depth, 8) + nk_attention_backward_keys_v128relaxed_k +
            nk_attention_panel_v128_k + 4) *
           nk_attention_backward_rows_v128relaxed_k;
}

/** A panel of F32 key and value rows below the depth limit, where the pack holds them past it,
 *  and the block scratch. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_bf16_v128relaxed_(nk_size_t depth) {
    nk_size_t const rows_values = depth > nk_attention_max_depth_v128_k
                                      ? 0
                                      : 2 * nk_attention_panel_v128_k * nk_size_round_up_to_multiple_(depth, 8);
    return (rows_values + nk_attention_backward_scratch_f32_v128relaxed_(depth)) * sizeof(nk_f32_t);
}

/** Widens the BF16 query row into @p query_row and copies the F32 dO row into @p gradient_row,
 *  both zeroed past @p depth to a multiple of 8, and returns D = dO · O against @p output_row. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_row_bf16_v128relaxed_(nk_byte_t const *query_source,
                                                                    nk_f32_t const *output_gradient_row,
                                                                    nk_f32_t const *output_row, nk_size_t depth,
                                                                    nk_f32_t *query_row, nk_f32_t *gradient_row) {
    v128_t dot_f32x4 = wasm_f32x4_splat(0.0f);
    for (nk_size_t channel = 0; channel < nk_size_round_up_to_multiple_(depth, 8); channel += 4) {
        nk_size_t const count = depth > channel ? depth - channel : 0, offset = count ? channel : 0;
        nk_b128_vec_t query_vec;
        nk_partial_load_b8x16_v128_(query_source + offset * sizeof(nk_bf16_t), &query_vec,
                                    (count < 4 ? count : 4) * sizeof(nk_bf16_t));
        wasm_v128_store(query_row + channel, wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(query_vec.v128), 16));
        v128_t const gradient_f32x4 = nk_dots_load_b32x4_v128relaxed_((nk_byte_t const *)(output_gradient_row + offset),
                                                                      count);
        dot_f32x4 = wasm_f32x4_relaxed_madd(
            gradient_f32x4, nk_dots_load_b32x4_v128relaxed_((nk_byte_t const *)(output_row + offset), count),
            dot_f32x4);
        wasm_v128_store(gradient_row + channel, gradient_f32x4);
    }
    return nk_reduce_add_f32x4_v128_(dot_f32x4);
}

/** Mantissas in [1, 2) of the lanes of @p values_f32x4, signs kept, and their powers of two in
 *  @p exponents_i32x4, subnormals included, as @c nk_split_f32_serial_ splits one value; zero and
 *  non-finite lanes are the caller's to mask. */
NUMKONG_INLINE v128_t nk_attention_backward_split_f32x4_v128relaxed_(v128_t values_f32x4, v128_t *exponents_i32x4) {
    v128_t const subnormal_i32x4 = wasm_i32x4_eq(wasm_v128_and(values_f32x4, wasm_i32x4_splat(0x7F800000)),
                                                 wasm_i32x4_splat(0));
    v128_t const wide_i32x4 = wasm_v128_bitselect(wasm_f32x4_mul(values_f32x4, wasm_f32x4_splat(16777216.0f)),
                                                  values_f32x4, subnormal_i32x4);
    v128_t const biased_i32x4 = wasm_v128_and(wasm_u32x4_shr(wide_i32x4, 23), wasm_i32x4_splat(0xFF));
    *exponents_i32x4 = wasm_i32x4_sub(wasm_i32x4_sub(biased_i32x4, wasm_i32x4_splat(127)),
                                      wasm_v128_and(subnormal_i32x4, wasm_i32x4_splat(24)));
    return wasm_v128_or(wasm_v128_and(wide_i32x4, wasm_i32x4_splat((nk_i32_t)0x807FFFFFu)),
                        wasm_i32x4_splat(0x3F800000));
}

/** 2 to each lane of @p exponents_i32x4, none above 127: normal down to 2⁻¹²⁶, subnormal down to
 *  2⁻¹⁴⁹, and zero below. */
NUMKONG_INLINE v128_t nk_attention_backward_power_i32x4_v128relaxed_(v128_t exponents_i32x4) {
    // WebAssembly shifts by one count, so 2ᵏ under 2⁻¹²⁶ is 2ᵏ⁺¹²⁶ times 2⁻¹²⁶, which is exact
    v128_t const normal_i32x4 = wasm_i32x4_shl(wasm_i32x4_add(exponents_i32x4, wasm_i32x4_splat(127)), 23);
    v128_t const lifted_i32x4 = wasm_i32x4_shl(wasm_i32x4_add(exponents_i32x4, wasm_i32x4_splat(126 + 127)), 23);
    v128_t const subnormal_f32x4 = wasm_f32x4_mul(lifted_i32x4, wasm_f32x4_splat(nk_f32_power_of_two_serial_(-126)));
    v128_t const is_normal_i32x4 = wasm_i32x4_ge(exponents_i32x4, wasm_i32x4_splat(-126));
    v128_t const is_subnormal_i32x4 = wasm_i32x4_ge(exponents_i32x4, wasm_i32x4_splat(-149));
    return wasm_v128_bitselect(normal_i32x4, wasm_v128_and(is_subnormal_i32x4, subnormal_f32x4), is_normal_i32x4);
}

/** dS of four rows against one key whose lanes in @p score_gradient_f32x4 overflowed through dP or
 *  D from finite dO, V and O: dO · (V − O) again, each term a mantissa product under the largest
 *  term's power of two, which @c nk_attention_backward_recentered_serial_ restores with P and the
 *  scale. V halves with O, so V − O never overflows, and lanes that meet a non-finite operand keep
 *  their IEEE result. Each lane's F32 dO row sits @p depth_padded after the previous one, from
 *  @p gradient_rows on. */
NUMKONG_INLINE v128_t nk_attention_backward_recenter_f32x4_v128relaxed_(
    v128_t score_gradient_f32x4, v128_t weight_f32x4, nk_f32_t const *gradient_rows, nk_size_t depth_padded,
    nk_f32_t const *value_row, nk_f32_t const *const *output_rows, nk_size_t depth, nk_f32_t scale) {
    v128_t const infinity_f32x4 = wasm_f32x4_splat(NUMKONG_F32_INF);
    if (wasm_i32x4_all_true(wasm_f32x4_lt(wasm_f32x4_abs(score_gradient_f32x4), infinity_f32x4)))
        return score_gradient_f32x4;
    v128_t const none_i32x4 = wasm_i32x4_splat(-(1 << 30)), half_f32x4 = wasm_f32x4_splat(0.5f);
    nk_f32_t gradients[4], weights[4];
    wasm_v128_store(gradients, score_gradient_f32x4), wasm_v128_store(weights, weight_f32x4);
    for (nk_size_t lane = 0; lane < 4; lane++) {
        if (!output_rows[lane] || nk_f32_is_finite_serial_(gradients[lane])) continue;
        v128_t finite_i32x4 = wasm_i32x4_splat(-1), largest_i32x4 = none_i32x4;
        // The first pass finds the largest term and the operands' finiteness, and discards its sum
        for (int pass = 0; pass < 2; pass++) {
            v128_t const pairs_i32x4 = wasm_i32x4_max(largest_i32x4,
                                                      wasm_i32x4_shuffle(largest_i32x4, largest_i32x4, 2, 3, 0, 1));
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base =
                wasm_i32x4_extract_lane(
                    wasm_i32x4_max(pairs_i32x4, wasm_i32x4_shuffle(pairs_i32x4, pairs_i32x4, 1, 0, 3, 2)), 0) -
                FLT_MAX_EXP / 2;
            v128_t sum_f32x4 = wasm_f32x4_splat(0.0f), compensation_f32x4 = wasm_f32x4_splat(0.0f);
            for (nk_size_t channel = 0; channel < depth; channel += 4) {
                nk_size_t const count = depth - channel;
                v128_t const value_f32x4 = nk_dots_load_b32x4_v128relaxed_((nk_byte_t const *)(value_row + channel),
                                                                           count);
                v128_t const output_f32x4 = nk_dots_load_b32x4_v128relaxed_(
                    (nk_byte_t const *)(output_rows[lane] + channel), count);
                v128_t const gradient_f32x4 = wasm_v128_load(gradient_rows + lane * depth_padded + channel);
                v128_t const difference_f32x4 = wasm_f32x4_sub(wasm_f32x4_mul(value_f32x4, half_f32x4),
                                                               wasm_f32x4_mul(output_f32x4, half_f32x4));
                v128_t gradient_exponents_i32x4, difference_exponents_i32x4;
                v128_t const gradient_mantissas_f32x4 = nk_attention_backward_split_f32x4_v128relaxed_(
                    gradient_f32x4, &gradient_exponents_i32x4);
                v128_t const difference_mantissas_f32x4 = nk_attention_backward_split_f32x4_v128relaxed_(
                    difference_f32x4, &difference_exponents_i32x4);
                v128_t const terms_i32x4 = wasm_i32x4_add(
                    wasm_i32x4_add(gradient_exponents_i32x4, difference_exponents_i32x4), wasm_i32x4_splat(1));
                v128_t const nonzero_i32x4 = wasm_v128_and(wasm_f32x4_ne(gradient_f32x4, wasm_f32x4_splat(0.0f)),
                                                           wasm_f32x4_ne(difference_f32x4, wasm_f32x4_splat(0.0f)));
                finite_i32x4 = wasm_v128_and(
                    finite_i32x4, wasm_v128_and(wasm_f32x4_lt(wasm_f32x4_abs(gradient_f32x4), infinity_f32x4),
                                                wasm_f32x4_lt(wasm_f32x4_abs(difference_f32x4), infinity_f32x4)));
                largest_i32x4 = wasm_i32x4_max(largest_i32x4,
                                               wasm_v128_bitselect(terms_i32x4, none_i32x4, nonzero_i32x4));
                v128_t const terms_f32x4 = wasm_f32x4_mul(
                    wasm_f32x4_mul(gradient_mantissas_f32x4, difference_mantissas_f32x4),
                    nk_attention_backward_power_i32x4_v128relaxed_(
                        wasm_i32x4_sub(terms_i32x4, wasm_i32x4_splat(base))));
                v128_t const term_f32x4 = wasm_v128_and(nonzero_i32x4, terms_f32x4);
                v128_t const running_f32x4 = wasm_f32x4_add(sum_f32x4, term_f32x4);
                v128_t const recovered_f32x4 = wasm_f32x4_sub(running_f32x4, sum_f32x4);
                compensation_f32x4 = wasm_f32x4_add(
                    compensation_f32x4,
                    wasm_f32x4_add(wasm_f32x4_sub(sum_f32x4, wasm_f32x4_sub(running_f32x4, recovered_f32x4)),
                                   wasm_f32x4_sub(term_f32x4, recovered_f32x4)));
                sum_f32x4 = running_f32x4;
            }
            if (!wasm_i32x4_all_true(finite_i32x4)) break;
            if (!pass) continue;
            nk_f32_t sums[4], compensations[4];
            wasm_v128_store(sums, sum_f32x4), wasm_v128_store(compensations, compensation_f32x4);
            gradients[lane] = nk_attention_backward_recentered_serial_(
                gradients[lane], nk_attention_backward_compensated_serial_(sums, compensations, 4), base, weights[lane],
                scale);
        }
    }
    return wasm_v128_load(gradients);
}

/** Weights P and score gradients dS of the key at @p position for the four block rows whose values
 *  start at @p log_sum_exp2, @p row_dots and the band bounds, from their Sᵀ and dPᵀ lanes. Rows
 *  outside whose band the key falls weigh zero, whatever their scores. The rows' dO, the key's V
 *  and their O serve @c nk_attention_backward_recenter_f32x4_v128relaxed_. */
NUMKONG_INLINE void nk_attention_backward_weights_f32x4_v128relaxed_(
    v128_t scores_f32x4, v128_t products_f32x4, nk_size_t position, nk_f32_t const *log_sum_exp2,
    nk_f32_t const *row_dots, nk_i32_t const *visible_begin, nk_i32_t const *visible_end, nk_f32_t const *gradient_rows,
    nk_size_t depth_padded, nk_f32_t const *value_row, nk_f32_t const *const *output_rows, nk_size_t depth,
    nk_f32_t scale, nk_f32_t scale2, nk_f32_t *weights, nk_f32_t *score_gradients) {
    v128_t const position_i32x4 = wasm_i32x4_splat((nk_i32_t)position);
    v128_t const visible_i32x4 = wasm_v128_and(wasm_i32x4_le(wasm_v128_load(visible_begin), position_i32x4),
                                               wasm_i32x4_lt(position_i32x4, wasm_v128_load(visible_end)));
    v128_t const exponent_f32x4 = wasm_f32x4_sub(wasm_f32x4_mul(scores_f32x4, wasm_f32x4_splat(scale2)),
                                                 wasm_v128_load(log_sum_exp2));
    v128_t const weight_f32x4 = wasm_v128_and(visible_i32x4, nk_exp2_f32x4_v128relaxed_(exponent_f32x4));
    v128_t const gradient_f32x4 = wasm_f32x4_mul(
        wasm_f32x4_mul(weight_f32x4, wasm_f32x4_sub(products_f32x4, wasm_v128_load(row_dots))),
        wasm_f32x4_splat(scale));
    wasm_v128_store(weights, weight_f32x4);
    wasm_v128_store(score_gradients, nk_attention_backward_recenter_f32x4_v128relaxed_(
                                         wasm_v128_and(visible_i32x4, gradient_f32x4), weight_f32x4, gradient_rows,
                                         depth_padded, value_row, output_rows, depth, scale));
}

/** Whether all @p count floats are finite; NaN and infinity alike fail. */
NUMKONG_INLINE int nk_attention_backward_finite_f32_v128relaxed_(nk_f32_t const *values, nk_size_t count) {
    v128_t const infinity_f32x4 = wasm_f32x4_splat(NUMKONG_F32_INF);
    v128_t finite_u32x4 = wasm_i32x4_splat(-1);
    for (nk_size_t index = 0; index < count; index += 4)
        finite_u32x4 = wasm_v128_and(finite_u32x4,
                                     wasm_f32x4_lt(wasm_f32x4_abs(nk_dots_load_b32x4_v128relaxed_(
                                                       (nk_byte_t const *)(values + index), count - index)),
                                                   infinity_f32x4));
    return wasm_i32x4_all_true(finite_u32x4);
}

/** The masked dV and dK of block row @p row, its dO channels in @p gradients_f32x4 and Q channels
 *  in @p queries_f32x4: it adds only into those of the tile's @p tile_live keys it sees. */
NUMKONG_INLINE void nk_attention_backward_keys_masked_f32x4x2_v128relaxed_(
    v128_t const gradients_f32x4[2], v128_t const queries_f32x4[2], nk_f32_t const *weights,
    nk_f32_t const *score_gradients, nk_size_t row, nk_size_t tile_first, nk_size_t tile_live,
    nk_i32_t const *visible_begin, nk_i32_t const *visible_end, v128_t value_gradients_f32x4[2][2],
    v128_t key_gradients_f32x4[2][2]) {
    nk_size_t const rows = nk_attention_backward_rows_v128relaxed_k;
    for (nk_size_t key = 0; key < tile_live; key++) {
        nk_i32_t const position = (nk_i32_t)(tile_first + key);
        if (position < visible_begin[row] || position >= visible_end[row]) continue;
        v128_t const weight_f32x4 = wasm_v128_load32_splat(weights + key * rows + row);
        v128_t const score_gradient_f32x4 = wasm_v128_load32_splat(score_gradients + key * rows + row);
        for (nk_size_t part = 0; part < 2; part++) {
            value_gradients_f32x4[key][part] = wasm_f32x4_relaxed_madd(weight_f32x4, gradients_f32x4[part],
                                                                       value_gradients_f32x4[key][part]);
            key_gradients_f32x4[key][part] = wasm_f32x4_relaxed_madd(score_gradient_f32x4, queries_f32x4[part],
                                                                     key_gradients_f32x4[key][part]);
        }
    }
}

/** One key tile of a backward block: Sᵀ and dPᵀ for two keys against the block's 16 rows, eight at
 *  a time, their weights P and score gradients dS, then dV and dK of those keys over the rows. Keys
 *  past @p tile_live repeat the last live row; they are invisible to every row and never stored.
 *  Unless @p finite_rows, a row adds only to the keys it sees wherever some row misses a key.
 *  Each row's O at @p output_rows serves @c nk_attention_backward_recenter_f32x4_v128relaxed_. */
NUMKONG_INLINE void nk_attention_backward_tile_f32x4x4_v128relaxed_(
    nk_f32_t const *keys, nk_f32_t const *values, nk_size_t row_values, nk_size_t tile_first, nk_size_t tile_live,
    nk_size_t key_first, nk_size_t depth, nk_size_t live_rows, nk_f32_t const *queries_transposed,
    nk_f32_t const *gradients_transposed, nk_f32_t const *query_rows, nk_f32_t const *gradient_rows,
    nk_f32_t const *log_sum_exp2, nk_f32_t const *row_dots, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    nk_f32_t const *const *output_rows, nk_f32_t scale, nk_f32_t scale2, nk_f32_t *weights, nk_f32_t *score_gradients,
    nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows, nk_size_t gradient_stride_floats, int finite_rows) {
    nk_size_t const rows = nk_attention_backward_rows_v128relaxed_k,
                    depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_f32_t const *key_rows[2], *value_rows[2];
    for (nk_size_t key = 0; key < 2; key++) {
        nk_size_t const offset = (tile_first - key_first + (key < tile_live ? key : tile_live - 1)) * row_values;
        key_rows[key] = keys + offset, value_rows[key] = values + offset;
    }
    nk_f32_t *tile_score_gradients = score_gradients + (tile_first - key_first) * rows;
    // Dead keys read their own zero weights, so no path reads memory this call did not write
    nk_f32_t *key_score_gradients[2];
    for (nk_size_t key = 0; key < 2; key++)
        key_score_gradients[key] = key < tile_live ? tile_score_gradients + key * rows : weights + key * rows;
    // Rows past the live ones are only read as whole quads below the next multiple of 8
    for (nk_size_t half = 0; half < live_rows; half += 8) {
        v128_t scores_f32x4[2][2], products_f32x4[2][2];
        for (nk_size_t key = 0; key < 2; key++)
            for (nk_size_t part = 0; part < 2; part++)
                scores_f32x4[key][part] = wasm_f32x4_splat(0.0f), products_f32x4[key][part] = wasm_f32x4_splat(0.0f);
        nk_f32_t const *queries = queries_transposed + half, *gradients = gradients_transposed + half;
        for (nk_size_t channel = 0; channel < depth; channel++) {
            v128_t const query0_f32x4 = wasm_v128_load(queries + channel * rows),
                         query1_f32x4 = wasm_v128_load(queries + channel * rows + 4);
            v128_t const gradient0_f32x4 = wasm_v128_load(gradients + channel * rows),
                         gradient1_f32x4 = wasm_v128_load(gradients + channel * rows + 4);
            for (nk_size_t key = 0; key < 2; key++) {
                v128_t const key_f32x4 = wasm_v128_load32_splat(key_rows[key] + channel);
                v128_t const value_f32x4 = wasm_v128_load32_splat(value_rows[key] + channel);
                scores_f32x4[key][0] = wasm_f32x4_relaxed_madd(key_f32x4, query0_f32x4, scores_f32x4[key][0]);
                scores_f32x4[key][1] = wasm_f32x4_relaxed_madd(key_f32x4, query1_f32x4, scores_f32x4[key][1]);
                products_f32x4[key][0] = wasm_f32x4_relaxed_madd(value_f32x4, gradient0_f32x4, products_f32x4[key][0]);
                products_f32x4[key][1] = wasm_f32x4_relaxed_madd(value_f32x4, gradient1_f32x4, products_f32x4[key][1]);
            }
        }
        for (nk_size_t key = 0; key < 2; key++)
            for (nk_size_t part = 0; part < 2; part++) {
                nk_size_t const row = half + part * 4;
                nk_attention_backward_weights_f32x4_v128relaxed_(
                    scores_f32x4[key][part], products_f32x4[key][part], tile_first + key, log_sum_exp2 + row,
                    row_dots + row, visible_begin + row, visible_end + row, gradient_rows + row * depth_padded,
                    depth_padded, value_rows[key], output_rows + row, depth, scale, scale2, weights + key * rows + row,
                    key_score_gradients[key] + row);
            }
    }
    // Zero weights of unseen keys times an infinite or NaN Q or dO would still be NaN
    int const masked = !finite_rows && !nk_attention_backward_covered_serial_(visible_begin, visible_end, live_rows,
                                                                              tile_first, tile_first + tile_live);
    for (nk_size_t channel = 0; channel < depth_padded; channel += 8) {
        nk_size_t const low_count = depth - channel, high_count = depth > channel + 4 ? depth - channel - 4 : 0;
        v128_t value_gradients_f32x4[2][2], key_gradients_f32x4[2][2];
        for (nk_size_t key = 0; key < 2; key++) {
            // A dead key loads nothing at the last live key's rows
            nk_size_t const live_key = key < tile_live ? key : tile_live - 1;
            nk_byte_t const *value_row =
                (nk_byte_t const *)(value_gradient_rows + (tile_first + live_key) * gradient_stride_floats + channel);
            nk_byte_t const *key_row = (nk_byte_t const *)(key_gradient_rows +
                                                           (tile_first + live_key) * gradient_stride_floats + channel);
            nk_size_t const live_low = key < tile_live ? low_count : 0, live_high = key < tile_live ? high_count : 0;
            // An empty high half reads at the row's start, as a pointer past the row is not formed
            nk_size_t const high_offset = live_high ? 4 * sizeof(nk_f32_t) : 0;
            value_gradients_f32x4[key][0] = nk_dots_load_b32x4_v128relaxed_(value_row, live_low);
            value_gradients_f32x4[key][1] = nk_dots_load_b32x4_v128relaxed_(value_row + high_offset, live_high);
            key_gradients_f32x4[key][0] = nk_dots_load_b32x4_v128relaxed_(key_row, live_low);
            key_gradients_f32x4[key][1] = nk_dots_load_b32x4_v128relaxed_(key_row + high_offset, live_high);
        }
        for (nk_size_t row = 0; masked && row < live_rows; row++) {
            nk_f32_t const *gradient_row = gradient_rows + row * depth_padded + channel;
            nk_f32_t const *query_row = query_rows + row * depth_padded + channel;
            v128_t const gradients_f32x4[2] = {wasm_v128_load(gradient_row), wasm_v128_load(gradient_row + 4)};
            v128_t const queries_f32x4[2] = {wasm_v128_load(query_row), wasm_v128_load(query_row + 4)};
            nk_attention_backward_keys_masked_f32x4x2_v128relaxed_(
                gradients_f32x4, queries_f32x4, weights, tile_score_gradients, row, tile_first, tile_live,
                visible_begin, visible_end, value_gradients_f32x4, key_gradients_f32x4);
        }
        for (nk_size_t row = 0; !masked && row < live_rows; row++) {
            nk_f32_t const *gradient_row = gradient_rows + row * depth_padded + channel;
            nk_f32_t const *query_row = query_rows + row * depth_padded + channel;
            v128_t const gradient0_f32x4 = wasm_v128_load(gradient_row),
                         gradient1_f32x4 = wasm_v128_load(gradient_row + 4);
            v128_t const query0_f32x4 = wasm_v128_load(query_row), query1_f32x4 = wasm_v128_load(query_row + 4);
            for (nk_size_t key = 0; key < 2; key++) {
                v128_t const weight_f32x4 = wasm_v128_load32_splat(weights + key * rows + row);
                v128_t const score_gradient_f32x4 = wasm_v128_load32_splat(key_score_gradients[key] + row);
                value_gradients_f32x4[key][0] = wasm_f32x4_relaxed_madd(weight_f32x4, gradient0_f32x4,
                                                                        value_gradients_f32x4[key][0]);
                value_gradients_f32x4[key][1] = wasm_f32x4_relaxed_madd(weight_f32x4, gradient1_f32x4,
                                                                        value_gradients_f32x4[key][1]);
                key_gradients_f32x4[key][0] = wasm_f32x4_relaxed_madd(score_gradient_f32x4, query0_f32x4,
                                                                      key_gradients_f32x4[key][0]);
                key_gradients_f32x4[key][1] = wasm_f32x4_relaxed_madd(score_gradient_f32x4, query1_f32x4,
                                                                      key_gradients_f32x4[key][1]);
            }
        }
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_u32_t *value_row = (nk_u32_t *)value_gradient_rows + (tile_first + key) * gradient_stride_floats +
                                  channel;
            nk_u32_t *key_row = (nk_u32_t *)key_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            nk_dots_store_b32x4_v128relaxed_(value_row, value_gradients_f32x4[key][0], low_count);
            nk_dots_store_b32x4_v128relaxed_(key_row, key_gradients_f32x4[key][0], low_count);
            if (!high_count) continue;
            nk_dots_store_b32x4_v128relaxed_(value_row + 4, value_gradients_f32x4[key][1], high_count);
            nk_dots_store_b32x4_v128relaxed_(key_row + 4, key_gradients_f32x4[key][1], high_count);
        }
    }
}

/** The masked dQ of the key at @p position, its F32 channels in @p keys_f32x4: the score gradients
 *  @p gradients of four rows times it, added only into the accumulators of the rows that see it. */
NUMKONG_INLINE void nk_attention_backward_queries_masked_f32x4x2_v128relaxed_(
    v128_t const keys_f32x4[2], nk_f32_t const *gradients, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    nk_i32_t position, v128_t accumulators_f32x4[4][2]) {
    for (nk_size_t row = 0; row < 4; row++) {
        if (position < visible_begin[row] || position >= visible_end[row]) continue;
        v128_t const gradient_f32x4 = wasm_v128_load32_splat(gradients + row);
        accumulators_f32x4[row][0] = wasm_f32x4_relaxed_madd(gradient_f32x4, keys_f32x4[0], accumulators_f32x4[row][0]);
        accumulators_f32x4[row][1] = wasm_f32x4_relaxed_madd(gradient_f32x4, keys_f32x4[1], accumulators_f32x4[row][1]);
    }
}

/** dQ of four block rows over keys @p range_begin up to @p range_end: the staged score gradients of
 *  the four rows, one broadcast each, times F32 key rows, 8 channels at a time. Unless
 *  @p finite_keys, a row adds only the keys it sees wherever one of the four misses a key. */
NUMKONG_INLINE void nk_attention_backward_queries_f32x4x2_v128relaxed_(
    nk_f32_t const *keys, nk_size_t row_values, nk_size_t key_first, nk_size_t range_begin, nk_size_t range_end,
    nk_size_t depth, nk_f32_t const *score_gradients, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    int finite_keys, nk_size_t first_row, nk_f32_t *const query_gradient_rows[4]) {
    nk_size_t const rows = nk_attention_backward_rows_v128relaxed_k;
    int masked = 0;
    for (nk_size_t row = 0; !finite_keys && row < 4; row++)
        masked |= query_gradient_rows[row] &&
                  !nk_attention_backward_covered_serial_(visible_begin + first_row + row, visible_end + first_row + row,
                                                         1, range_begin, range_end);
    for (nk_size_t channel = 0; channel < depth; channel += 8) {
        nk_size_t const low_count = depth - channel, high_count = depth > channel + 4 ? depth - channel - 4 : 0;
        // An empty high half reads at the chunk's start, as a pointer past the row is not formed
        nk_size_t const high_offset = high_count ? 4 * sizeof(nk_f32_t) : 0;
        v128_t accumulators_f32x4[4][2];
        for (nk_size_t row = 0; row < 4; row++) {
            accumulators_f32x4[row][0] = accumulators_f32x4[row][1] = wasm_f32x4_splat(0.0f);
            if (!query_gradient_rows[row]) continue;
            nk_byte_t const *query_row = (nk_byte_t const *)(query_gradient_rows[row] + channel);
            accumulators_f32x4[row][0] = nk_dots_load_b32x4_v128relaxed_(query_row, low_count);
            accumulators_f32x4[row][1] = nk_dots_load_b32x4_v128relaxed_(query_row + high_offset, high_count);
        }
        for (nk_size_t position = range_begin; masked && position < range_end; position++) {
            nk_byte_t const *key_row = (nk_byte_t const *)(keys + (position - key_first) * row_values + channel);
            v128_t const keys_f32x4[2] = {nk_dots_load_b32x4_v128relaxed_(key_row, low_count),
                                          nk_dots_load_b32x4_v128relaxed_(key_row + high_offset, high_count)};
            nk_attention_backward_queries_masked_f32x4x2_v128relaxed_(
                keys_f32x4, score_gradients + (position - key_first) * rows + first_row, visible_begin + first_row,
                visible_end + first_row, (nk_i32_t)position, accumulators_f32x4);
        }
        for (nk_size_t position = range_begin; !masked && position < range_end; position++) {
            nk_byte_t const *key_row = (nk_byte_t const *)(keys + (position - key_first) * row_values + channel);
            v128_t const key0_f32x4 = nk_dots_load_b32x4_v128relaxed_(key_row, low_count);
            v128_t const key1_f32x4 = nk_dots_load_b32x4_v128relaxed_(key_row + high_offset, high_count);
            nk_f32_t const *gradients = score_gradients + (position - key_first) * rows + first_row;
            for (nk_size_t row = 0; row < 4; row++) {
                v128_t const gradient_f32x4 = wasm_v128_load32_splat(gradients + row);
                accumulators_f32x4[row][0] = wasm_f32x4_relaxed_madd(gradient_f32x4, key0_f32x4,
                                                                     accumulators_f32x4[row][0]);
                accumulators_f32x4[row][1] = wasm_f32x4_relaxed_madd(gradient_f32x4, key1_f32x4,
                                                                     accumulators_f32x4[row][1]);
            }
        }
        for (nk_size_t row = 0; row < 4; row++) {
            if (!query_gradient_rows[row]) continue;
            nk_dots_store_b32x4_v128relaxed_((nk_u32_t *)query_gradient_rows[row] + channel, accumulators_f32x4[row][0],
                                             low_count);
            if (high_count)
                nk_dots_store_b32x4_v128relaxed_((nk_u32_t *)query_gradient_rows[row] + channel + 4,
                                                 accumulators_f32x4[row][1], high_count);
        }
    }
}

/**
 *  @brief BF16 attention backward of task @p task_index over keys @p key_begin up to @p key_end on
 *      WebAssembly, whose F32 rows start at @p keys and @p values, @p row_values apart, adding into
 *      gradients zeroed by @c nk_attention_backward_zero_v128relaxed_.
 *
 *  NEON's block order with two keys per tile, as an engine may map 128-bit registers onto 16:
 *  blocks of 16 rows walk the task's heads and rows in order, each against key tiles of its band.
 *  Sᵀ and dPᵀ broadcast key and value channels over transposed Q and dO, dV and dK add over the
 *  block's rows, and dQ adds over the staged score gradients of the whole range.
 */
NUMKONG_INLINE void nk_attention_backward_keys_f32_v128relaxed_(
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
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const position_count = key_lengths[segment_index];
    nk_size_t const row_count = query_offsets[segment_index + 1] - query_offsets[segment_index];
    nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth;
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const rows = nk_attention_backward_rows_v128relaxed_k,
                    depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_f32_t *queries_transposed = scratch, *gradients_transposed = queries_transposed + depth_padded * rows;
    nk_f32_t *query_rows = gradients_transposed + depth_padded * rows,
             *gradient_rows = query_rows + rows * depth_padded;
    nk_f32_t *weights = gradient_rows + rows * depth_padded;
    nk_f32_t *score_gradients = weights + nk_attention_backward_keys_v128relaxed_k * rows;
    nk_f32_t *log_sum_exp2 = score_gradients + nk_attention_panel_v128_k * rows;
    nk_f32_t *row_dots = log_sum_exp2 + rows;
    nk_i32_t *visible_begin = (nk_i32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_size_t const block_rows_total = head_group_size * row_count;
    int const finite_keys = nk_attention_backward_finite_f32_v128relaxed_(keys, (key_end - key_begin) * row_values);
    for (nk_size_t block_first = 0; block_first < block_rows_total; block_first += rows) {
        nk_size_t const live_rows = block_rows_total - block_first < rows ? block_rows_total - block_first : rows;
        nk_size_t range_begin = key_end, range_end = key_begin;
        for (nk_size_t row = 0; row < rows; row++) {
            nk_size_t visible_first = 0, visible_last = 0;
            if (row < live_rows)
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)((block_first + row) % row_count),
                                            position_count, &visible_first, &visible_last);
            if (visible_first < key_begin) visible_first = key_begin;
            if (visible_last > key_end) visible_last = key_end;
            if (visible_first < visible_last)
                range_begin = nk_min_of_two(range_begin, visible_first),
                range_end = nk_max_of_two(range_end, visible_last);
            else visible_first = visible_last = 0;
            visible_begin[row] = (nk_i32_t)visible_first, visible_end[row] = (nk_i32_t)visible_last;
        }
        if (range_begin >= range_end) continue;
        nk_f32_t *query_gradient_rows[nk_attention_backward_rows_v128relaxed_k];
        nk_f32_t const *output_rows[nk_attention_backward_rows_v128relaxed_k];
        for (nk_size_t row = 0; row < rows; row++) {
            nk_f32_t *query_row = query_rows + row * depth_padded, *gradient_row = gradient_rows + row * depth_padded;
            query_gradient_rows[row] = 0, output_rows[row] = 0;
            row_dots[row] = 0, log_sum_exp2[row] = 0;
            // A row seeing no key of the panel is dead: staged as zero, its dQ untouched
            if (visible_begin[row] < visible_end[row]) {
                nk_size_t const flat = block_first + row, row_index = flat % row_count;
                nk_size_t const head_index = key_value_head_index * head_group_size + flat / row_count;
                nk_size_t const token = query_offsets[segment_index] + row_index;
                nk_size_t const first_output = token * output_stride_floats + head_index * depth;
                row_dots[row] = nk_attention_backward_row_bf16_v128relaxed_(
                    (nk_byte_t const *)queries + token * query_stride + head_index * depth * sizeof(nk_bf16_t),
                    output_gradient + first_output, output + first_output, depth, query_row, gradient_row);
                log_sum_exp2[row] = log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_;
                query_gradient_rows[row] = query_gradient + token * query_gradient_stride_floats + head_index * depth;
                output_rows[row] = output + first_output;
            }
            else {
                nk_attention_backward_zero_row_v128relaxed_(query_row, depth_padded);
                nk_attention_backward_zero_row_v128relaxed_(gradient_row, depth_padded);
            }
        }
        nk_dots_transpose_rows_b32_v128relaxed_((nk_u32_t const *)query_rows, depth_padded * sizeof(nk_f32_t), 0,
                                                depth_padded, rows, (nk_u32_t *)queries_transposed, rows);
        nk_dots_transpose_rows_b32_v128relaxed_((nk_u32_t const *)gradient_rows, depth_padded * sizeof(nk_f32_t), 0,
                                                depth_padded, rows, (nk_u32_t *)gradients_transposed, rows);
        int const finite_rows = nk_attention_backward_finite_f32_v128relaxed_(query_rows, 2 * rows * depth_padded);
        for (nk_size_t tile_first = range_begin; tile_first < range_end;
             tile_first += nk_attention_backward_keys_v128relaxed_k) {
            nk_size_t const tile_live = range_end - tile_first < nk_attention_backward_keys_v128relaxed_k
                                            ? range_end - tile_first
                                            : nk_attention_backward_keys_v128relaxed_k;
            nk_attention_backward_tile_f32x4x4_v128relaxed_(
                keys, values, row_values, tile_first, tile_live, key_begin, depth, live_rows, queries_transposed,
                gradients_transposed, query_rows, gradient_rows, log_sum_exp2, row_dots, visible_begin, visible_end,
                output_rows, scale, scale2, weights, score_gradients, key_gradient + first_gradient,
                value_gradient + first_gradient, gradient_stride_floats, finite_rows);
        }
        for (nk_size_t row = 0; row < live_rows; row += 4) {
            nk_f32_t *const four_rows[4] = {query_gradient_rows[row], query_gradient_rows[row + 1],
                                            query_gradient_rows[row + 2], query_gradient_rows[row + 3]};
            nk_attention_backward_queries_f32x4x2_v128relaxed_(keys, row_values, key_begin, range_begin, range_end,
                                                               depth, score_gradients, visible_begin, visible_end,
                                                               finite_keys, row, four_rows);
        }
    }
}

/**
 *  @brief BF16 attention backward on WebAssembly: per task, zeroes its gradient rows, then per
 *      512-key panel runs @c nk_attention_backward_keys_f32_v128relaxed_ over F32 keys and values.
 *
 *  Up to the depth limit, the pack's BF16 rows padded to 8 widen into the panel at @p rows, with
 *  the block scratch after it; past it the pack holds serial F32 rows, read in place, and @p rows
 *  is the block scratch alone.
 */
NUMKONG_INLINE void nk_attention_backward_bf16_v128relaxed_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_stride,
    nk_size_t output_stride, nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale,
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    int const unpacks = depth <= nk_attention_max_depth_v128_k;
    nk_size_t const row_values = unpacks ? nk_size_round_up_to_multiple_(depth, 8) : depth;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_v128_k * row_values;
    nk_f32_t *scratch = unpacks ? values + nk_attention_panel_v128_k * row_values : rows;
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const head_bytes = slot_positions * row_values * (unpacks ? sizeof(nk_bf16_t) : sizeof(nk_f32_t));
        nk_byte_t const *keys_head = payload_base + payload_offsets[segment_index] +
                                     task_index % key_value_head_count * head_bytes;
        nk_byte_t const *values_head = keys_head + key_value_head_count * head_bytes;
        nk_attention_backward_zero_v128relaxed_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                head_count, depth, query_offsets, query_gradient_stride,
                                                key_value_gradient_stride, task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_v128_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_v128_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_v128_k;
            if (unpacks)
                nk_attention_unpack_bf16_v128relaxed_(keys_head, values_head, depth, key_begin, key_end, keys, values);
            else keys = (nk_f32_t *)keys_head + key_begin * depth, values = (nk_f32_t *)values_head + key_begin * depth;
            nk_attention_backward_keys_f32_v128relaxed_(queries, key_value_packed, keys, values, row_values, output,
                                                        output_gradient, log_sum_exp, query_gradient, key_gradient,
                                                        value_gradient, head_count, depth, query_offsets, query_stride,
                                                        output_stride, query_gradient_stride, key_value_gradient_stride,
                                                        scale, band, task_index, key_begin, key_end, scratch);
        }
    }
}

/** E4M3 attention core over raw-encoded planes: per query row, panel-flash with an exact online
 *  correction; queries widen once per row, planes widen in-loop. */
NUMKONG_INLINE void nk_attention_packed_e4m3_v128relaxed_(                                           //
    nk_e4m3_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                           //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale,  //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) {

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
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_e4m3_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_v128_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_max_depth_v128_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_v128_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_v128_k];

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
                nk_attention_widen_e4m3_v128relaxed_((char const *)queries + (query_first + row_idx) * query_stride +
                                                         head_idx * depth * sizeof(nk_e4m3_t),
                                                     query_row, depth, depth_padded);
                for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                    wasm_v128_store(output_row + channel_idx, wasm_f32x4_splat(0.0f));
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_e4m3_v128relaxed_(query_row, scores,
                                                                keys_plane + panel_start * plane_row_bytes,
                                                                panel_length, depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_v128relaxed_(scores, panel_length, scale2,
                                                                                        &running_max2, &running_sum);
                    nk_attention_scale_row_v128relaxed_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_e4m3_v128relaxed_(output_row, scores,
                                                                values_plane + panel_start * plane_row_bytes,
                                                                panel_length, depth_padded, plane_row_bytes);
                }

                nk_size_t const token = query_first + row_idx;
                nk_attention_store_row_v128relaxed_(output + token * output_stride_floats + head_idx * depth,
                                                    output_row, depth, running_sum > 0 ? 1 / running_sum : 0.0f);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
}

#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes =
        depth > nk_attention_max_depth_v128_k
            ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth * sizeof(nk_f32_t))
            : nk_attention_pack_size_v128_(key_value_head_count, depth, token_count, segment_count, sizeof(nk_bf16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_v128relaxed(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_v128relaxed(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_v128_k) {
        nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_v128relaxed_k);
        return nk_success_k;
    }
    nk_attention_pack_v128_(keys, values, sizeof(nk_bf16_t), key_value_head_count, depth, key_offsets, key_lengths,
                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                            nk_cap_v128relaxed_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_bf16_t const *keys, nk_size_t key_stride,
                                                             nk_bf16_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_v128relaxed_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_v128_k)
        nk_attention_append_bf16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_v128_(keys, values, sizeof(nk_bf16_t), append_counts, key_stride, value_stride,
                                  key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_v128relaxed(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_v128relaxed_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_v128_k)
        nk_attention_packed_bf16_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
    else
        nk_attention_packed_bf16_v128relaxed_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_v128relaxed_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_v128relaxed_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_bf16_v128relaxed_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_v128relaxed_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes =
        depth > nk_attention_max_depth_v128_k
            ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth * sizeof(nk_f32_t))
            : nk_attention_pack_size_v128_(key_value_head_count, depth, token_count, segment_count, sizeof(nk_e4m3_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_v128relaxed(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_v128relaxed(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride, nk_e4m3_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_v128_k) {
        nk_attention_pack_e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_v128relaxed_k);
        return nk_success_k;
    }
    nk_attention_pack_v128_(keys, values, sizeof(nk_e4m3_t), key_value_head_count, depth, key_offsets, key_lengths,
                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                            nk_cap_v128relaxed_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_e4m3_t const *keys, nk_size_t key_stride,
                                                             nk_e4m3_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_v128relaxed_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_v128_k)
        nk_attention_append_e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_v128_(keys, values, sizeof(nk_e4m3_t), append_counts, key_stride, value_stride,
                                  key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_v128relaxed(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_v128relaxed_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_v128_k)
        nk_attention_packed_e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
    else
        nk_attention_packed_e4m3_v128relaxed_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_I8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = depth > nk_attention_max_depth_v128_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth)
                : nk_attention_pack_size_v128_(key_value_head_count, depth, token_count, segment_count, 1);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_v128relaxed(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_v128relaxed(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_v128_k) {
        nk_attention_pack_i8_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                     key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                     nk_cap_v128relaxed_k);
        return nk_success_k;
    }
    nk_attention_pack_v128_(keys, values, 1, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                            key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_v128relaxed_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_i8_v128relaxed(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_i8_t const *keys, nk_size_t key_stride,
                                                           nk_i8_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_v128relaxed_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_v128_k)
        nk_attention_append_i8_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    else
        nk_attention_append_v128_(keys, values, 1, append_counts, key_stride, value_stride, key_value_packed,
                                  tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_v128relaxed(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_v128relaxed(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_v128relaxed_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_v128_k) {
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
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const depth_full16 = depth_padded & ~(nk_size_t)15;
    nk_size_t const depth_padded16 = nk_size_round_up_to_multiple_(depth_padded, 16);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_v128_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_i8_t query_i8[nk_attention_max_depth_v128_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_v128_k];
    nk_align_(64) nk_i32_t scores[nk_attention_panel_v128_k];
    nk_align_(64) nk_u8_t weights[nk_attention_panel_v128_k];
    nk_align_(64) nk_i32_t panel_acc[nk_attention_max_depth_v128_k]; // per-panel integer P × V accumulator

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
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_i8_t const *query_source = (nk_i8_t const *)nk_advance_bytes_const_(
                                                  queries, (query_first + row_idx) * query_stride) +
                                              head_idx * depth;
                nk_size_t channel_idx = 0;
                for (; channel_idx + 16 <= depth; channel_idx += 16)
                    wasm_v128_store(query_i8 + channel_idx, wasm_v128_load(query_source + channel_idx));
                for (; channel_idx < depth; channel_idx++) query_i8[channel_idx] = query_source[channel_idx];
                for (; channel_idx < depth_padded16; channel_idx++) query_i8[channel_idx] = 0;
                for (channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                    wasm_v128_store(output_row + channel_idx, wasm_f32x4_splat(0.0f));
                nk_i32_t running_max = NUMKONG_I32_MIN;
                nk_f32_t running_sum = 0;
                nk_i32_t const scale_fixed = (nk_i32_t)(scale2 * 32768.0f + 0.5f); // Q15 scale for the integer exp
                nk_i32_t const delta_floor = // score delta below which every weight quantizes to zero
                    scale_fixed > 0 ? -(nk_i32_t)((10u << 15) / (nk_u32_t)scale_fixed) - 1 : 0;

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_size_t position_idx;
                    for (position_idx = 0; position_idx < panel_length; position_idx++) {
                        char const *keys_row = keys_plane + (panel_start + position_idx) * depth_padded;
                        v128_t sum_i32x4 = wasm_i32x4_splat(0);
                        v128_t correction_i16x8 = wasm_i16x8_splat(0);
                        for (channel_idx = 0; channel_idx < depth_full16; channel_idx += 16) {
                            v128_t query_i8x16 = wasm_v128_load(query_i8 + channel_idx);
                            v128_t keys_i8x16 = wasm_v128_load(keys_row + channel_idx);
                            v128_t keys_neg_mask_i8x16 = wasm_i8x16_lt(keys_i8x16, wasm_i8x16_splat(0));
                            v128_t keys_7bit_i8x16 = wasm_v128_and(keys_i8x16, wasm_i8x16_splat(0x7F));
                            sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(query_i8x16, keys_7bit_i8x16, sum_i32x4);
                            correction_i16x8 = wasm_i16x8_add(
                                correction_i16x8,
                                wasm_i16x8_extadd_pairwise_i8x16(wasm_v128_and(query_i8x16, keys_neg_mask_i8x16)));
                        }
                        if (channel_idx < depth_padded) { // trailing 8-channel chunk; upper I8 lanes zero on both sides
                            v128_t query_i8x16 = wasm_v128_load64_zero(query_i8 + channel_idx);
                            v128_t keys_i8x16 = wasm_v128_load64_zero(keys_row + channel_idx);
                            v128_t keys_neg_mask_i8x16 = wasm_i8x16_lt(keys_i8x16, wasm_i8x16_splat(0));
                            v128_t keys_7bit_i8x16 = wasm_v128_and(keys_i8x16, wasm_i8x16_splat(0x7F));
                            sum_i32x4 = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(query_i8x16, keys_7bit_i8x16, sum_i32x4);
                            correction_i16x8 = wasm_i16x8_add(
                                correction_i16x8,
                                wasm_i16x8_extadd_pairwise_i8x16(wasm_v128_and(query_i8x16, keys_neg_mask_i8x16)));
                        }
                        v128_t correction_i32x4 = wasm_i32x4_extadd_pairwise_i16x8(correction_i16x8);
                        v128_t score_i32x4 = wasm_i32x4_sub(sum_i32x4,
                                                            wasm_i32x4_mul(correction_i32x4, wasm_i32x4_splat(128)));
                        scores[position_idx] = nk_reduce_add_i32x4_v128_(score_i32x4);
                    }

                    v128_t max_i32x4 = wasm_i32x4_splat(NUMKONG_I32_MIN);
                    // exact integer panel max over the raw I32 scores
                    for (position_idx = 0; position_idx + 4 <= panel_length; position_idx += 4)
                        max_i32x4 = wasm_i32x4_max(max_i32x4, wasm_v128_load(scores + position_idx));
                    v128_t hmax_i32x4 = wasm_i32x4_max(max_i32x4, wasm_i32x4_shuffle(max_i32x4, max_i32x4, 2, 3, 0, 1));
                    hmax_i32x4 = wasm_i32x4_max(hmax_i32x4, wasm_i32x4_shuffle(hmax_i32x4, hmax_i32x4, 1, 0, 3, 2));
                    nk_i32_t panel_max = wasm_i32x4_extract_lane(hmax_i32x4, 0);
                    for (; position_idx < panel_length; position_idx++)
                        if (scores[position_idx] > panel_max) panel_max = scores[position_idx];
                    nk_i32_t const new_max = running_max > panel_max ? running_max : panel_max;
                    nk_f32_t const correction = wasm_f32x4_extract_lane(
                        nk_exp2_f32x4_v128relaxed_(
                            wasm_f32x4_splat(((nk_f32_t)running_max - (nk_f32_t)new_max) * scale2)),
                        0);
                    running_max = new_max;

                    v128_t const new_max_i32x4 = wasm_i32x4_splat(new_max);
                    v128_t const scale_fixed_i32x4 = wasm_i32x4_splat(scale_fixed);
                    v128_t const delta_floor_i32x4 = wasm_i32x4_splat(delta_floor);
                    v128_t panel_sum_i32x4 = wasm_i32x4_splat(0);
                    for (position_idx = 0; position_idx + 4 <= panel_length; position_idx += 4) {
                        v128_t delta_i32x4 = wasm_i32x4_max(
                            wasm_i32x4_sub(wasm_v128_load(scores + position_idx), new_max_i32x4), delta_floor_i32x4);
                        v128_t weight_i32x4 = nk_exp2_u8_i32x4_v128_(wasm_i32x4_mul(delta_i32x4, scale_fixed_i32x4));
                        panel_sum_i32x4 = wasm_i32x4_add(panel_sum_i32x4, weight_i32x4);
                        v128_t weight_i16x8 = wasm_i16x8_narrow_i32x4(weight_i32x4, weight_i32x4);
                        wasm_v128_store32_lane(weights + position_idx,
                                               wasm_u8x16_narrow_i16x8(weight_i16x8, weight_i16x8), 0);
                    }
                    if (position_idx < panel_length) { // masked vector tail — inactive lanes forced to a zero weight
                        v128_t const lane_index_i32x4 = wasm_i32x4_make(0, 1, 2, 3);
                        v128_t const tail_mask_i32x4 = wasm_i32x4_lt(
                            lane_index_i32x4, wasm_i32x4_splat((nk_i32_t)(panel_length - position_idx)));
                        v128_t delta_i32x4 = wasm_i32x4_max(
                            wasm_i32x4_sub(wasm_v128_load(scores + position_idx), new_max_i32x4), delta_floor_i32x4);
                        v128_t weight_i32x4 = wasm_v128_and(
                            nk_exp2_u8_i32x4_v128_(wasm_i32x4_mul(delta_i32x4, scale_fixed_i32x4)), tail_mask_i32x4);
                        panel_sum_i32x4 = wasm_i32x4_add(panel_sum_i32x4, weight_i32x4);
                        v128_t weight_i16x8 = wasm_i16x8_narrow_i32x4(weight_i32x4, weight_i32x4);
                        wasm_v128_store32_lane(weights + position_idx,
                                               wasm_u8x16_narrow_i16x8(weight_i16x8, weight_i16x8), 0);
                    }
                    running_sum = running_sum * correction + (nk_f32_t)nk_reduce_add_i32x4_v128_(panel_sum_i32x4);

                    // Integer P × V: zero the panel accumulator, sum U8 · I8 products per non-zero
                    // position, then drain.
                    for (channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                        wasm_v128_store(panel_acc + channel_idx, wasm_i32x4_splat(0));
                    for (position_idx = 0; position_idx < panel_length; position_idx++) {
                        nk_u8_t const weight_u8 = weights[position_idx];
                        // Sparse U8 weights: skipping dead positions is the kernel's lever.
                        if (weight_u8 == 0) continue;
                        v128_t const weight_i32x4 = wasm_i32x4_splat((nk_i32_t)weight_u8);
                        char const *values_row = values_plane + (panel_start + position_idx) * depth_padded;
                        channel_idx = 0;
                        // One 16-byte V load, widened to four i32x4.
                        for (; channel_idx < depth_full16; channel_idx += 16) {
                            v128_t values_i8x16 = wasm_v128_load(values_row + channel_idx);
                            v128_t low_i16x8 = wasm_i16x8_extend_low_i8x16(values_i8x16);
                            v128_t high_i16x8 = wasm_i16x8_extend_high_i8x16(values_i8x16);
                            v128_t v0_i32x4 = wasm_i32x4_extend_low_i16x8(low_i16x8);
                            v128_t v1_i32x4 = wasm_i32x4_extend_high_i16x8(low_i16x8);
                            v128_t v2_i32x4 = wasm_i32x4_extend_low_i16x8(high_i16x8);
                            v128_t v3_i32x4 = wasm_i32x4_extend_high_i16x8(high_i16x8);
                            wasm_v128_store(panel_acc + channel_idx + 0,
                                            wasm_i32x4_add(wasm_v128_load(panel_acc + channel_idx + 0),
                                                           wasm_i32x4_mul(weight_i32x4, v0_i32x4)));
                            wasm_v128_store(panel_acc + channel_idx + 4,
                                            wasm_i32x4_add(wasm_v128_load(panel_acc + channel_idx + 4),
                                                           wasm_i32x4_mul(weight_i32x4, v1_i32x4)));
                            wasm_v128_store(panel_acc + channel_idx + 8,
                                            wasm_i32x4_add(wasm_v128_load(panel_acc + channel_idx + 8),
                                                           wasm_i32x4_mul(weight_i32x4, v2_i32x4)));
                            wasm_v128_store(panel_acc + channel_idx + 12,
                                            wasm_i32x4_add(wasm_v128_load(panel_acc + channel_idx + 12),
                                                           wasm_i32x4_mul(weight_i32x4, v3_i32x4)));
                        }
                        if (channel_idx < depth_padded) { // trailing 8-channel chunk; upper V lanes unused
                            v128_t values_i8x16 = wasm_v128_load64_zero(values_row + channel_idx);
                            v128_t low_i16x8 = wasm_i16x8_extend_low_i8x16(values_i8x16);
                            v128_t v0_i32x4 = wasm_i32x4_extend_low_i16x8(low_i16x8);
                            v128_t v1_i32x4 = wasm_i32x4_extend_high_i16x8(low_i16x8);
                            wasm_v128_store(panel_acc + channel_idx + 0,
                                            wasm_i32x4_add(wasm_v128_load(panel_acc + channel_idx + 0),
                                                           wasm_i32x4_mul(weight_i32x4, v0_i32x4)));
                            wasm_v128_store(panel_acc + channel_idx + 4,
                                            wasm_i32x4_add(wasm_v128_load(panel_acc + channel_idx + 4),
                                                           wasm_i32x4_mul(weight_i32x4, v1_i32x4)));
                        }
                    }
                    v128_t const correction_f32x4 = wasm_f32x4_splat(correction);
                    // drain: O = O · correction + panel_acc; products < 2^24 are exact in F32
                    for (channel_idx = 0; channel_idx < depth_padded; channel_idx += 4)
                        wasm_v128_store(
                            output_row + channel_idx,
                            wasm_f32x4_add(wasm_f32x4_mul(wasm_v128_load(output_row + channel_idx), correction_f32x4),
                                           wasm_f32x4_convert_i32x4(wasm_v128_load(panel_acc + channel_idx))));
                }

                nk_f32_t const inverse_sum = running_sum > 0 ? 1 / running_sum : 0.0f;
                v128_t const inverse_sum_f32x4 = wasm_f32x4_splat(inverse_sum);
                nk_size_t const token = query_first + row_idx;
                nk_f32_t *destination = output + token * output_stride_floats + head_idx * depth;
                for (channel_idx = 0; channel_idx + 4 <= depth; channel_idx += 4)
                    wasm_v128_store(destination + channel_idx,
                                    wasm_f32x4_mul(wasm_v128_load(output_row + channel_idx), inverse_sum_f32x4));
                for (; channel_idx < depth; channel_idx++)
                    destination[channel_idx] = output_row[channel_idx] * inverse_sum;
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(
                        (nk_f32_t)running_max * scale2, running_sum / 255.0f);
            }
        }
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif // NUMKONG_TARGET_V128RELAXED

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128RELAXED_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_ATTENTION_V128RELAXED_H
