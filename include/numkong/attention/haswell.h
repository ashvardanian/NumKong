/**
 *  @file include/numkong/attention/haswell.h
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Ragged attention for AVX2 Haswell generation CPUs.
 *
 *  @sa c/numkong/attention.h
 *
 *  Compatibility backend for AVX2/FMA machines. Storage follows the <tt>dots/haswell.h</tt> conventions
 *  exactly: both BF16 and E4M3 stay in their source encoding at rest — packing is a raw strided-row
 *  copy — and every value widens to F32 on the fly inside the compute loops, 8-wide on the FMA
 *  ports. That keeps the packed KV cache at 2 or even 1 byte per scalar, trading a couple of
 *  unpacking ops per FMA for halved-to-quartered streaming traffic, the same call the GEMM family
 *  made for this ISA.
 *
 *  The panel structure matches the family design — per query row, KV is swept in panels with an
 *  exact online correction and the family's base-2 degree-7 softmax polynomial; scores keep four KV
 *  rows in flight. Packed payload per segment: K planes then V planes,
 *  <tt>[key_value_head][position][channel]</tt> in the source dtype with channels zero-padded to a
 *  multiple of 8, each plane spanning the segment's slot with zero rows past its keys, which
 *  appends fill in place; I8 keys sit in eight-position tiles of channel pairs. <tt>depth > 256</tt>
 *  routes to the width-agnostic serial kernel.
 */
#ifndef NUMKONG_ATTENTION_HASWELL_H
#define NUMKONG_ATTENTION_HASWELL_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`
#include "numkong/cast/haswell.h"     // `nk_load_bf16x8_to_f32x8_haswell_`
#include "numkong/dots/haswell.h"     // `nk_dots_transpose_b32x8x8_haswell_`
#include "numkong/each/haswell.h"     // `nk_exp2_f32x8_haswell_`, `nk_exp2_u8_i32x8_haswell_`
#include "numkong/reduce/haswell.h"   // `nk_reduce_add_f32x8_haswell_`, `nk_reduce_max_f32x8_haswell_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2")
#endif

enum {

    /** KV panel width in positions; the F32 score row (2 KB) stays L1-resident. */
    nk_attention_panel_haswell_k = 512,

    /** Widest head this backend handles in registers; larger heads route to the serial kernel. */
    nk_attention_max_depth_haswell_k = 256,

    /** Query rows of a backward block, two registers of F32 lanes in every Sᵀ and dPᵀ tile. */
    nk_attention_backward_rows_haswell_k = 16,

    /** Keys of a backward register tile, as many as the 16 AVX2 registers hold beside the rows. */
    nk_attention_backward_keys_haswell_k = 2,
};

/** Widens 8 raw plane scalars (BF16 or E4M3 at rest) to F32 inside the hot loops. */
NUMKONG_INLINE __m256 nk_attention_load_bf16x8_haswell_(void const *plane_chunk) {
    nk_b256_vec_t widened;
    nk_load_bf16x8_to_f32x8_haswell_(plane_chunk, &widened);
    return widened.ymm_ps;
}

NUMKONG_INLINE __m256 nk_attention_load_e4m3x8_haswell_(void const *plane_chunk) {
    nk_b256_vec_t widened;
    nk_load_e4m3x8_to_f32x8_haswell_(plane_chunk, &widened);
    return widened.ymm_ps;
}

/** Widens @p count raw query elements to F32 into @p destination, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_widen_bf16_haswell_(void const *source, nk_f32_t *destination, nk_size_t count,
                                                     nk_size_t padded) {
    nk_size_t channel_idx = 0;
    nk_b256_vec_t widened;
    for (; channel_idx + 8 <= count; channel_idx += 8) {
        nk_load_bf16x8_to_f32x8_haswell_((nk_bf16_t const *)source + channel_idx, &widened);
        _mm256_storeu_ps(destination + channel_idx, widened.ymm_ps);
    }
    if (channel_idx < count) {
        nk_partial_load_bf16x8_to_f32x8_haswell_((nk_bf16_t const *)source + channel_idx, &widened,
                                                 count - channel_idx);
        _mm256_storeu_ps(destination + channel_idx, widened.ymm_ps);
        channel_idx += 8;
    }
    for (; channel_idx < padded; channel_idx += 8) _mm256_storeu_ps(destination + channel_idx, _mm256_setzero_ps());
}

NUMKONG_INLINE void nk_attention_widen_e4m3_haswell_(void const *source, nk_f32_t *destination, nk_size_t count,
                                                     nk_size_t padded) {
    nk_size_t channel_idx = 0;
    nk_b256_vec_t widened;
    for (; channel_idx + 8 <= count; channel_idx += 8) {
        nk_load_e4m3x8_to_f32x8_haswell_((nk_e4m3_t const *)source + channel_idx, &widened);
        _mm256_storeu_ps(destination + channel_idx, widened.ymm_ps);
    }
    if (channel_idx < count) {
        nk_partial_load_e4m3x8_to_f32x8_haswell_((nk_e4m3_t const *)source + channel_idx, &widened,
                                                 count - channel_idx);
        _mm256_storeu_ps(destination + channel_idx, widened.ymm_ps);
        channel_idx += 8;
    }
    for (; channel_idx < padded; channel_idx += 8) _mm256_storeu_ps(destination + channel_idx, _mm256_setzero_ps());
}

/** Bytes of a pack whose planes keep the source encoding, like the dots family, past the serial
 *  depths in F32. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_haswell_(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_size_t element_bytes) {
    nk_size_t const unit_bytes = depth > nk_attention_max_depth_haswell_k
                                     ? depth * sizeof(nk_f32_t)
                                     : nk_size_round_up_to_multiple_(depth, 8) * element_bytes;
    return nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, unit_bytes);
}

/** Copies @p count contiguous 16-bit values into @p destination, zeroing it up to @p padded. */
NUMKONG_INLINE void nk_attention_copy_row_b16_haswell_(void const *source, void *destination, nk_size_t count,
                                                       nk_size_t padded) {
    nk_b256_vec_t chunk_vec;
    for (nk_size_t index = 0; index < padded; index += 16) {
        nk_size_t const chunk = index < count ? (count - index < 16 ? count - index : 16) : 0;
        nk_partial_load_b16x16_haswell_((nk_byte_t const *)source + index * sizeof(nk_u16_t), &chunk_vec, chunk);
        nk_partial_store_b16x16_haswell_(&chunk_vec, (nk_u16_t *)destination + index,
                                         padded - index < 16 ? padded - index : 16);
    }
}

/** Copies @p count contiguous bytes into @p destination, zeroing it up to @p padded. */
NUMKONG_INLINE void nk_attention_copy_row_b8_haswell_(void const *source, void *destination, nk_size_t count,
                                                      nk_size_t padded) {
    nk_b256_vec_t chunk_vec;
    for (nk_size_t index = 0; index < padded; index += 32) {
        nk_size_t const chunk = index < count ? (count - index < 32 ? count - index : 32) : 0;
        nk_partial_load_b8x32_haswell_((nk_byte_t const *)source + index, &chunk_vec, chunk);
        nk_partial_store_b8x32_haswell_(&chunk_vec, (nk_u8_t *)destination + index,
                                        padded - index < 32 ? padded - index : 32);
    }
}

/** BF16 row repack: the source encoding is preserved, tails zero-padded. */
NUMKONG_INLINE void nk_attention_pack_bf16_haswell_(                                   //
    nk_bf16_t const *keys, nk_bf16_t const *values,                                    //
    nk_size_t key_value_head_count, nk_size_t depth,                                   //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed,              //
    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, padded_row_bytes, nk_cap_haswell_k);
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
            nk_attention_copy_row_b16_haswell_(keys_row, keys_plane + position_idx * padded_row_bytes, depth,
                                               depth_padded);
            nk_attention_copy_row_b16_haswell_(values_row, values_plane + position_idx * padded_row_bytes, depth,
                                               depth_padded);
        }
    }
}

/** E4M3 row repack: the source encoding is preserved, tails zero-padded. */
NUMKONG_INLINE void nk_attention_pack_e4m3_haswell_(                                   //
    nk_e4m3_t const *keys, nk_e4m3_t const *values,                                    //
    nk_size_t key_value_head_count, nk_size_t depth,                                   //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed,              //
    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const padded_row_bytes = depth_padded * sizeof(nk_e4m3_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, padded_row_bytes, nk_cap_haswell_k);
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
                                   key_value_head_idx * depth * sizeof(nk_e4m3_t);
            char const *values_row = (char const *)values + (position_first + position_idx) * value_stride +
                                     key_value_head_idx * depth * sizeof(nk_e4m3_t);
            nk_attention_copy_row_b8_haswell_(keys_row, keys_plane + position_idx * padded_row_bytes, depth,
                                              depth_padded);
            nk_attention_copy_row_b8_haswell_(values_row, values_plane + position_idx * padded_row_bytes, depth,
                                              depth_padded);
        }
    }
}

/** Appends rows after each segment's keys in a Haswell BF16 pack, using its own row writer. */
NUMKONG_INLINE void nk_attention_append_bf16_haswell_(nk_bf16_t const *keys, nk_bf16_t const *values,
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
            nk_attention_copy_row_b16_haswell_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                (task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_copy_row_b16_haswell_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                (task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Widens keys @p key_begin up to @p key_end into F32 rows as wide as the pack's. */
NUMKONG_INLINE void nk_attention_unpack_bf16_haswell_(nk_byte_t const *keys_head, nk_byte_t const *values_head,
                                                      nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                      nk_f32_t *keys, nk_f32_t *values) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_bf16_t);
    for (nk_size_t position_index = key_begin; position_index < key_end; position_index++) {
        nk_size_t const first_value = (position_index - key_begin) * depth_padded;
        nk_attention_widen_bf16_haswell_(keys_head + position_index * row_bytes, keys + first_value, depth,
                                         depth_padded);
        nk_attention_widen_bf16_haswell_(values_head + position_index * row_bytes, values + first_value, depth,
                                         depth_padded);
    }
}

/** Appends rows after each segment's keys in a Haswell E4M3 pack, using its own row writer. */
NUMKONG_INLINE void nk_attention_append_e4m3_haswell_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                      nk_u32_t const *append_counts, nk_size_t key_stride,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8),
                    row_bytes = depth_padded * sizeof(nk_e4m3_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_copy_row_b8_haswell_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_e4m3_t),
                (task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_copy_row_b8_haswell_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_e4m3_t),
                (task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Appends rows to a Haswell I8 pack: each key row into its lane of an eight-position tile of
 *  channel pairs, as the pack's transpose lays it, and each value row padded. */
NUMKONG_INLINE void nk_attention_append_i8_haswell_(nk_i8_t const *keys, nk_i8_t const *values,
                                                    nk_u32_t const *append_counts, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8), depth_pairs = depth_padded / 2;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 8, depth_padded, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_i8_t const *keys_row = (nk_i8_t const *)nk_advance_bytes_const_(keys, source * key_stride) +
                                      task.key_value_head * depth;
            nk_byte_t *keys_lane = task.keys_plane + position / 8 * depth_pairs * 16 + position % 8 * 2;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                keys_lane[channel_idx / 2 * 16 + channel_idx % 2] = (nk_byte_t)keys_row[channel_idx];
            nk_attention_copy_row_b8_haswell_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth,
                task.values_plane + position * depth_padded, depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Panel max, online correction and exp2 in place for one query row; returns the correction
 *  2^(m_old − m_new) the caller applies to its output row. */
NUMKONG_INLINE nk_f32_t nk_attention_softmax_panel_haswell_(nk_f32_t *scores, nk_size_t panel_length, nk_f32_t scale2,
                                                            nk_f32_t *running_max2, nk_f32_t *running_sum) {
    __m256 max_f32x8 = _mm256_set1_ps(NUMKONG_F32_MIN);
    nk_size_t position_idx = 0;
    for (; position_idx + 8 <= panel_length; position_idx += 8)
        max_f32x8 = _mm256_max_ps(max_f32x8, _mm256_loadu_ps(scores + position_idx));
    nk_f32_t panel_max2 = nk_reduce_max_f32x8_haswell_(max_f32x8) * scale2;
    for (; position_idx < panel_length; position_idx++) {
        nk_f32_t const scaled2 = scores[position_idx] * scale2;
        if (scaled2 > panel_max2) panel_max2 = scaled2;
    }
    nk_f32_t const new_max2 = *running_max2 > panel_max2 ? *running_max2 : panel_max2;
    nk_f32_t const correction = _mm256_cvtss_f32(nk_exp2_f32x8_haswell_(_mm256_set1_ps(*running_max2 - new_max2)));
    *running_max2 = new_max2;

    __m256 const scale2_f32x8 = _mm256_set1_ps(scale2);
    __m256 const max2_f32x8 = _mm256_set1_ps(new_max2);
    __m256 sum_f32x8 = _mm256_setzero_ps();
    for (position_idx = 0; position_idx + 8 <= panel_length; position_idx += 8) {
        __m256 weights_f32x8 = nk_exp2_f32x8_haswell_(
            _mm256_fmsub_ps(_mm256_loadu_ps(scores + position_idx), scale2_f32x8, max2_f32x8));
        sum_f32x8 = _mm256_add_ps(sum_f32x8, weights_f32x8);
        _mm256_storeu_ps(scores + position_idx, weights_f32x8);
    }
    if (position_idx < panel_length) { // masked tail keeps the vector rounding mode end-to-end
        __m256i const lane_index_i32x8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i const tail_mask_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(panel_length - position_idx)),
                                                           lane_index_i32x8);
        __m256 weights_f32x8 = nk_exp2_f32x8_haswell_(
            _mm256_fmsub_ps(_mm256_maskload_ps(scores + position_idx, tail_mask_i32x8), scale2_f32x8, max2_f32x8));
        weights_f32x8 = _mm256_and_ps(weights_f32x8, _mm256_castsi256_ps(tail_mask_i32x8));
        sum_f32x8 = _mm256_add_ps(sum_f32x8, weights_f32x8);
        _mm256_maskstore_ps(scores + position_idx, tail_mask_i32x8, weights_f32x8);
    }
    *running_sum = *running_sum * correction + nk_reduce_add_f32x8_haswell_(sum_f32x8);
    return correction;
}

NUMKONG_INLINE void nk_attention_zero_row_haswell_(nk_f32_t *output_row, nk_size_t depth_padded) {
    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
        _mm256_store_ps(output_row + channel_idx, _mm256_setzero_ps());
}

NUMKONG_INLINE void nk_attention_scale_row_haswell_(nk_f32_t *output_row, nk_size_t depth_padded, nk_f32_t factor) {
    __m256 const factor_f32x8 = _mm256_set1_ps(factor);
    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
        _mm256_store_ps(output_row + channel_idx,
                        _mm256_mul_ps(_mm256_load_ps(output_row + channel_idx), factor_f32x8));
}

/** Writes @p depth channels of @p output_row, scaled by @p inverse_sum, to @p destination. */
NUMKONG_INLINE void nk_attention_store_row_haswell_(nk_f32_t *destination, nk_f32_t const *output_row, nk_size_t depth,
                                                    nk_f32_t inverse_sum) {
    __m256 const inverse_sum_f32x8 = _mm256_set1_ps(inverse_sum);
    nk_size_t channel_idx = 0;
    for (; channel_idx + 8 <= depth; channel_idx += 8)
        _mm256_storeu_ps(destination + channel_idx,
                         _mm256_mul_ps(_mm256_load_ps(output_row + channel_idx), inverse_sum_f32x8));
    for (; channel_idx < depth; channel_idx++) destination[channel_idx] = output_row[channel_idx] * inverse_sum;
}

/** Scores of one panel of BF16 keys against the widened query, four KV rows in flight. */
NUMKONG_INLINE void nk_attention_scores_panel_bf16_haswell_(nk_f32_t const *query_row, nk_f32_t *scores,
                                                            char const *keys_rows, nk_size_t panel_length,
                                                            nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        char const *keys_row = keys_rows + position_idx * plane_row_bytes;
        __m256 accumulator0_f32x8 = _mm256_setzero_ps(), accumulator1_f32x8 = _mm256_setzero_ps();
        __m256 accumulator2_f32x8 = _mm256_setzero_ps(), accumulator3_f32x8 = _mm256_setzero_ps();
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            __m256 const query_f32x8 = _mm256_load_ps(query_row + channel_idx);
            nk_size_t const chunk_bytes = channel_idx * sizeof(nk_bf16_t);
            accumulator0_f32x8 = _mm256_fmadd_ps(query_f32x8, nk_attention_load_bf16x8_haswell_(keys_row + chunk_bytes),
                                                 accumulator0_f32x8);
            accumulator1_f32x8 = _mm256_fmadd_ps(
                query_f32x8, nk_attention_load_bf16x8_haswell_(keys_row + plane_row_bytes + chunk_bytes),
                accumulator1_f32x8);
            accumulator2_f32x8 = _mm256_fmadd_ps(
                query_f32x8, nk_attention_load_bf16x8_haswell_(keys_row + 2 * plane_row_bytes + chunk_bytes),
                accumulator2_f32x8);
            accumulator3_f32x8 = _mm256_fmadd_ps(
                query_f32x8, nk_attention_load_bf16x8_haswell_(keys_row + 3 * plane_row_bytes + chunk_bytes),
                accumulator3_f32x8);
        }
        scores[position_idx + 0] = nk_reduce_add_f32x8_haswell_(accumulator0_f32x8);
        scores[position_idx + 1] = nk_reduce_add_f32x8_haswell_(accumulator1_f32x8);
        scores[position_idx + 2] = nk_reduce_add_f32x8_haswell_(accumulator2_f32x8);
        scores[position_idx + 3] = nk_reduce_add_f32x8_haswell_(accumulator3_f32x8);
    }
    for (; position_idx < panel_length; position_idx++) {
        char const *keys_row = keys_rows + position_idx * plane_row_bytes;
        __m256 accumulator_f32x8 = _mm256_setzero_ps();
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
            accumulator_f32x8 = _mm256_fmadd_ps(
                _mm256_load_ps(query_row + channel_idx),
                nk_attention_load_bf16x8_haswell_(keys_row + channel_idx * sizeof(nk_bf16_t)), accumulator_f32x8);
        scores[position_idx] = nk_reduce_add_f32x8_haswell_(accumulator_f32x8);
    }
}

/** Scores of one panel of E4M3 keys against the widened query, four KV rows in flight. */
NUMKONG_INLINE void nk_attention_scores_panel_e4m3_haswell_(nk_f32_t const *query_row, nk_f32_t *scores,
                                                            char const *keys_rows, nk_size_t panel_length,
                                                            nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    nk_size_t position_idx = 0;
    for (; position_idx + 4 <= panel_length; position_idx += 4) {
        char const *keys_row = keys_rows + position_idx * plane_row_bytes;
        __m256 accumulator0_f32x8 = _mm256_setzero_ps(), accumulator1_f32x8 = _mm256_setzero_ps();
        __m256 accumulator2_f32x8 = _mm256_setzero_ps(), accumulator3_f32x8 = _mm256_setzero_ps();
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8) {
            __m256 const query_f32x8 = _mm256_load_ps(query_row + channel_idx);
            nk_size_t const chunk_bytes = channel_idx * sizeof(nk_e4m3_t);
            accumulator0_f32x8 = _mm256_fmadd_ps(query_f32x8, nk_attention_load_e4m3x8_haswell_(keys_row + chunk_bytes),
                                                 accumulator0_f32x8);
            accumulator1_f32x8 = _mm256_fmadd_ps(
                query_f32x8, nk_attention_load_e4m3x8_haswell_(keys_row + plane_row_bytes + chunk_bytes),
                accumulator1_f32x8);
            accumulator2_f32x8 = _mm256_fmadd_ps(
                query_f32x8, nk_attention_load_e4m3x8_haswell_(keys_row + 2 * plane_row_bytes + chunk_bytes),
                accumulator2_f32x8);
            accumulator3_f32x8 = _mm256_fmadd_ps(
                query_f32x8, nk_attention_load_e4m3x8_haswell_(keys_row + 3 * plane_row_bytes + chunk_bytes),
                accumulator3_f32x8);
        }
        scores[position_idx + 0] = nk_reduce_add_f32x8_haswell_(accumulator0_f32x8);
        scores[position_idx + 1] = nk_reduce_add_f32x8_haswell_(accumulator1_f32x8);
        scores[position_idx + 2] = nk_reduce_add_f32x8_haswell_(accumulator2_f32x8);
        scores[position_idx + 3] = nk_reduce_add_f32x8_haswell_(accumulator3_f32x8);
    }
    for (; position_idx < panel_length; position_idx++) {
        char const *keys_row = keys_rows + position_idx * plane_row_bytes;
        __m256 accumulator_f32x8 = _mm256_setzero_ps();
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
            accumulator_f32x8 = _mm256_fmadd_ps(
                _mm256_load_ps(query_row + channel_idx),
                nk_attention_load_e4m3x8_haswell_(keys_row + channel_idx * sizeof(nk_e4m3_t)), accumulator_f32x8);
        scores[position_idx] = nk_reduce_add_f32x8_haswell_(accumulator_f32x8);
    }
}

/** Adds the panel's weights, each rounded once to BF16, times its BF16 value rows into
 *  @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_bf16_haswell_(nk_f32_t *output_row, nk_f32_t const *scores,
                                                            char const *values_rows, nk_size_t panel_length,
                                                            nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        __m256 const weight_f32x8 = nk_bf16x8_to_f32x8_haswell_(
            nk_f32x8_to_bf16x8_haswell_(_mm256_set1_ps(scores[position_idx])));
        char const *values_row = values_rows + position_idx * plane_row_bytes;
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
            _mm256_store_ps(
                output_row + channel_idx,
                _mm256_fmadd_ps(weight_f32x8,
                                nk_attention_load_bf16x8_haswell_(values_row + channel_idx * sizeof(nk_bf16_t)),
                                _mm256_load_ps(output_row + channel_idx)));
    }
}

/** Adds the panel's weights, each rounded once to F16, times its E4M3 value rows into
 *  @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_e4m3_haswell_(nk_f32_t *output_row, nk_f32_t const *scores,
                                                            char const *values_rows, nk_size_t panel_length,
                                                            nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        __m256 const weight_f32x8 = _mm256_cvtph_ps(
            _mm256_cvtps_ph(_mm256_set1_ps(scores[position_idx]), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        char const *values_row = values_rows + position_idx * plane_row_bytes;
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
            _mm256_store_ps(
                output_row + channel_idx,
                _mm256_fmadd_ps(weight_f32x8,
                                nk_attention_load_e4m3x8_haswell_(values_row + channel_idx * sizeof(nk_e4m3_t)),
                                _mm256_load_ps(output_row + channel_idx)));
    }
}

/** BF16 attention core over raw-encoded planes: per query row, panel-flash with an exact online
 *  correction; scores keep four KV rows in flight, widening in-loop. */
NUMKONG_INLINE void nk_attention_packed_bf16_haswell_(                                               //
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
    nk_size_t const panel_width = nk_attention_panel_haswell_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_max_depth_haswell_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_haswell_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_haswell_k];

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
                nk_attention_widen_bf16_haswell_((char const *)queries + (query_first + row_idx) * query_stride +
                                                     head_idx * depth * sizeof(nk_bf16_t),
                                                 query_row, depth, depth_padded);
                nk_attention_zero_row_haswell_(output_row, depth_padded);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_bf16_haswell_(query_row, scores,
                                                            keys_plane + panel_start * plane_row_bytes, panel_length,
                                                            depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_haswell_(scores, panel_length, scale2,
                                                                                    &running_max2, &running_sum);
                    nk_attention_scale_row_haswell_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_bf16_haswell_(output_row, scores,
                                                            values_plane + panel_start * plane_row_bytes, panel_length,
                                                            depth_padded, plane_row_bytes);
                }

                nk_size_t const token = query_first + row_idx;
                nk_attention_store_row_haswell_(output + token * output_stride_floats + head_idx * depth, output_row,
                                                depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
}

/** Lanes of the eight channels from @p channel that fall below @p depth, as an AVX2 mask. */
NUMKONG_INLINE __m256i nk_attention_channel_mask_haswell_(nk_size_t channel, nk_size_t depth) {
    nk_size_t const live = channel < depth ? depth - channel : 0;
    return _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(live < 8 ? live : 8)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

/** Zeroes @p count floats of a gradient row, the tail through a mask. */
NUMKONG_INLINE void nk_attention_backward_zero_row_haswell_(nk_f32_t *row, nk_size_t count) {
    for (nk_size_t channel = 0; channel < count; channel += 8)
        _mm256_maskstore_ps(row + channel, nk_attention_channel_mask_haswell_(channel, count), _mm256_setzero_ps());
}

/** F32 scratch values of one backward block at @p depth channels padded to 8: Qᵀ, dOᵀ, Q and dO
 *  rows, one key tile's weights, a whole panel's score gradients, and four values per row. */
NUMKONG_INLINE nk_size_t nk_attention_backward_scratch_f32_haswell_(nk_size_t depth) {
    return (4 * nk_size_round_up_to_multiple_(depth, 8) + nk_attention_backward_keys_haswell_k +
            nk_attention_panel_haswell_k + 4) *
           nk_attention_backward_rows_haswell_k;
}

/** A panel of F32 key and value rows below the depth limit, where the pack holds them past it,
 *  and the block scratch. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_bf16_haswell_(nk_size_t depth) {
    nk_size_t const rows_values = depth > nk_attention_max_depth_haswell_k
                                      ? 0
                                      : 2 * nk_attention_panel_haswell_k * nk_size_round_up_to_multiple_(depth, 8);
    return (rows_values + nk_attention_backward_scratch_f32_haswell_(depth)) * sizeof(nk_f32_t);
}

/** Whether all @p count floats are finite; NaN and infinity alike fail. */
NUMKONG_INLINE int nk_attention_backward_finite_f32_haswell_(nk_f32_t const *values, nk_size_t count) {
    __m256 const magnitude_f32x8 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 finite_f32x8 = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
    for (nk_size_t index = 0; index < count; index += 8) {
        __m256i const live_i32x8 = nk_attention_channel_mask_haswell_(index, count);
        __m256 const value_f32x8 = _mm256_and_ps(_mm256_maskload_ps(values + index, live_i32x8), magnitude_f32x8);
        finite_f32x8 = _mm256_and_ps(finite_f32x8,
                                     _mm256_cmp_ps(value_f32x8, _mm256_set1_ps(NUMKONG_F32_INF), _CMP_LT_OQ));
    }
    return _mm256_movemask_ps(finite_f32x8) == 0xFF;
}

/** Mantissas in [1, 2) of @p values_f32x8, signs kept, and their exponents at @p exponents_i32x8,
 *  subnormals included, as @c nk_split_f32_serial_ splits each lane; zero lanes give zero. */
NUMKONG_INLINE __m256 nk_attention_backward_split_f32x8_haswell_(__m256 values_f32x8, __m256i *exponents_i32x8) {
    __m256 const magnitude_f32x8 = _mm256_and_ps(values_f32x8, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)));
    __m256 const subnormal_f32x8 = _mm256_cmp_ps(magnitude_f32x8, _mm256_set1_ps(0x1p-126f), _CMP_LT_OQ);
    __m256i const bits_i32x8 = _mm256_castps_si256(
        _mm256_blendv_ps(values_f32x8, _mm256_mul_ps(values_f32x8, _mm256_set1_ps(0x1p24f)), subnormal_f32x8));
    __m256i const biased_i32x8 = _mm256_and_si256(_mm256_srli_epi32(bits_i32x8, 23), _mm256_set1_epi32(0xFF));
    *exponents_i32x8 = _mm256_sub_epi32(_mm256_sub_epi32(biased_i32x8, _mm256_set1_epi32(127)),
                                        _mm256_and_si256(_mm256_castps_si256(subnormal_f32x8), _mm256_set1_epi32(24)));
    __m256 const mantissa_f32x8 = _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_and_si256(bits_i32x8, _mm256_set1_epi32((int)0x807FFFFF)), _mm256_set1_epi32(0x3F800000)));
    return _mm256_and_ps(mantissa_f32x8, _mm256_cmp_ps(magnitude_f32x8, _mm256_setzero_ps(), _CMP_NEQ_OQ));
}

/** 2 to each lane of @p exponents_i32x8, none above 127: subnormal down to 2⁻¹⁴⁹, zero below. */
NUMKONG_INLINE __m256 nk_attention_backward_power_i32x8_haswell_(__m256i exponents_i32x8) {
    __m256i const normal_i32x8 = _mm256_slli_epi32(_mm256_add_epi32(exponents_i32x8, _mm256_set1_epi32(127)), 23);
    // Shift counts past 31, negative ones included, give zero
    __m256i const subnormal_i32x8 = _mm256_sllv_epi32(_mm256_set1_epi32(1),
                                                      _mm256_add_epi32(exponents_i32x8, _mm256_set1_epi32(149)));
    __m256i const is_normal_i32x8 = _mm256_cmpgt_epi32(exponents_i32x8, _mm256_set1_epi32(-127));
    return _mm256_castsi256_ps(_mm256_blendv_epi8(subnormal_i32x8, normal_i32x8, is_normal_i32x8));
}

/** dS of 8 rows against one key whose lanes in @p score_gradient_f32x8 are not finite: where dO, V
 *  and O are finite, dO · (V − O) again as mantissa products under their largest exponent, then P
 *  and the scale through the serial @c nk_attention_backward_recentered_serial_. F32 dO rows sit
 *  @p depth_padded apart, from the first at @p gradient_rows. */
NUMKONG_INLINE __m256 nk_attention_backward_recenter_f32x8_haswell_(__m256 score_gradient_f32x8, __m256 weight_f32x8,
                                                                    nk_f32_t const *gradient_rows,
                                                                    nk_size_t depth_padded, nk_f32_t const *value_row,
                                                                    nk_f32_t const *const *output_rows, nk_size_t depth,
                                                                    nk_f32_t scale) {
    __m256 const abs_f32x8 = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)),
                 infinity_f32x8 = _mm256_set1_ps(NUMKONG_F32_INF), half_f32x8 = _mm256_set1_ps(0.5f);
    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(score_gradient_f32x8, abs_f32x8), infinity_f32x8, _CMP_LT_OQ)) ==
        0xFF)
        return score_gradient_f32x8;
    nk_f32_t gradients[8], weights[8];
    _mm256_storeu_ps(gradients, score_gradient_f32x8), _mm256_storeu_ps(weights, weight_f32x8);
    for (nk_size_t lane = 0; lane < 8; lane++) {
        if (!output_rows[lane] || nk_f32_is_finite_serial_(gradients[lane])) continue;
        nk_f32_t const *gradient_row = gradient_rows + lane * depth_padded;
        __m256 finite_f32x8 = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        __m256i largest_i32x8 = _mm256_set1_epi32(-(1 << 30));
        for (nk_size_t channel = 0; channel < depth; channel += 8) {
            __m256i const channel_i32x8 = nk_attention_channel_mask_haswell_(channel, depth);
            __m256 const gradient_f32x8 = _mm256_loadu_ps(gradient_row + channel);
            __m256 const difference_f32x8 = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_maskload_ps(value_row + channel, channel_i32x8), half_f32x8),
                _mm256_mul_ps(_mm256_maskload_ps(output_rows[lane] + channel, channel_i32x8), half_f32x8));
            finite_f32x8 = _mm256_and_ps(
                finite_f32x8,
                _mm256_and_ps(_mm256_cmp_ps(_mm256_and_ps(gradient_f32x8, abs_f32x8), infinity_f32x8, _CMP_LT_OQ),
                              _mm256_cmp_ps(_mm256_and_ps(difference_f32x8, abs_f32x8), infinity_f32x8, _CMP_LT_OQ)));
            __m256i gradient_exponent_i32x8, difference_exponent_i32x8;
            __m256 const gradient_mantissa_f32x8 = nk_attention_backward_split_f32x8_haswell_(gradient_f32x8,
                                                                                              &gradient_exponent_i32x8);
            __m256 const difference_mantissa_f32x8 = nk_attention_backward_split_f32x8_haswell_(
                difference_f32x8, &difference_exponent_i32x8);
            __m256 const nonzero_f32x8 = _mm256_cmp_ps(
                _mm256_mul_ps(gradient_mantissa_f32x8, difference_mantissa_f32x8), _mm256_setzero_ps(), _CMP_NEQ_OQ);
            largest_i32x8 = _mm256_blendv_epi8(
                largest_i32x8,
                _mm256_max_epi32(largest_i32x8, _mm256_add_epi32(gradient_exponent_i32x8, difference_exponent_i32x8)),
                _mm256_castps_si256(nonzero_f32x8));
        }
        if (_mm256_movemask_ps(finite_f32x8) != 0xFF) continue;
        // Terms sum under 2 to half the exponent range, so the small ones stay normal
        nk_i32_t const base = nk_reduce_max_i32x8_haswell_(largest_i32x8) + 1 - FLT_MAX_EXP / 2;
        __m256i const base_i32x8 = _mm256_set1_epi32(base - 1);
        __m256 centered_f32x8 = _mm256_setzero_ps(), compensation_f32x8 = _mm256_setzero_ps();
        for (nk_size_t channel = 0; channel < depth; channel += 8) {
            __m256i const channel_i32x8 = nk_attention_channel_mask_haswell_(channel, depth);
            __m256 const difference_f32x8 = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_maskload_ps(value_row + channel, channel_i32x8), half_f32x8),
                _mm256_mul_ps(_mm256_maskload_ps(output_rows[lane] + channel, channel_i32x8), half_f32x8));
            __m256i gradient_exponent_i32x8, difference_exponent_i32x8;
            __m256 const gradient_mantissa_f32x8 = nk_attention_backward_split_f32x8_haswell_(
                _mm256_loadu_ps(gradient_row + channel), &gradient_exponent_i32x8);
            __m256 const difference_mantissa_f32x8 = nk_attention_backward_split_f32x8_haswell_(
                difference_f32x8, &difference_exponent_i32x8);
            __m256 const product_f32x8 = _mm256_mul_ps(gradient_mantissa_f32x8, difference_mantissa_f32x8);
            // Zero lanes take no part in the largest exponent, so their factors may be infinite
            __m256 const nonzero_f32x8 = _mm256_cmp_ps(product_f32x8, _mm256_setzero_ps(), _CMP_NEQ_OQ);
            __m256 const factor_f32x8 = nk_attention_backward_power_i32x8_haswell_(
                _mm256_sub_epi32(_mm256_add_epi32(gradient_exponent_i32x8, difference_exponent_i32x8), base_i32x8));
            __m256 const term_f32x8 = _mm256_mul_ps(product_f32x8, _mm256_and_ps(nonzero_f32x8, factor_f32x8));
            __m256 const running_f32x8 = _mm256_add_ps(centered_f32x8, term_f32x8);
            __m256 const recovered_f32x8 = _mm256_sub_ps(running_f32x8, centered_f32x8);
            compensation_f32x8 = _mm256_add_ps(
                compensation_f32x8,
                _mm256_add_ps(_mm256_sub_ps(centered_f32x8, _mm256_sub_ps(running_f32x8, recovered_f32x8)),
                              _mm256_sub_ps(term_f32x8, recovered_f32x8)));
            centered_f32x8 = running_f32x8;
        }
        nk_f32_t sums[8], compensations[8];
        _mm256_storeu_ps(sums, centered_f32x8), _mm256_storeu_ps(compensations, compensation_f32x8);
        gradients[lane] = nk_attention_backward_recentered_serial_(
            gradients[lane], nk_attention_backward_compensated_serial_(sums, compensations, 8), base, weights[lane],
            scale);
    }
    return _mm256_loadu_ps(gradients);
}

/** One key tile of a backward block: Sᵀ and dPᵀ for two keys against the block's 16 rows, their
 *  weights P and score gradients dS, then dV and dK of those keys over the rows. A key past
 *  @p tile_live repeats the last live row; it is invisible to every row and never stored.
 *  Unless @p finite_rows, a row adds only to the keys it sees wherever some row misses a key.
 *  Each row's O at @p output_rows serves @c nk_attention_backward_recenter_f32x8_haswell_. */
NUMKONG_INLINE void nk_attention_backward_tile_f32x8x2_haswell_(
    nk_f32_t const *keys, nk_f32_t const *values, nk_size_t row_values, nk_size_t tile_first, nk_size_t tile_live,
    nk_size_t key_first, nk_size_t depth, nk_size_t live_rows, nk_f32_t const *queries_transposed,
    nk_f32_t const *gradients_transposed, nk_f32_t const *query_rows, nk_f32_t const *gradient_rows,
    nk_f32_t const *log_sum_exp2, nk_f32_t const *row_dots, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    nk_f32_t const *const *output_rows, nk_f32_t scale, nk_f32_t scale2, nk_f32_t *weights, nk_f32_t *score_gradients,
    nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows, nk_size_t gradient_stride_floats, int finite_rows) {
    nk_size_t const rows = nk_attention_backward_rows_haswell_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_f32_t const *key_rows[2], *value_rows[2];
    for (nk_size_t key = 0; key < 2; key++) {
        nk_size_t const offset = (tile_first - key_first + (key < tile_live ? key : tile_live - 1)) * row_values;
        key_rows[key] = keys + offset, value_rows[key] = values + offset;
    }
    __m256 scores_f32x8[2][2], products_f32x8[2][2];
    for (nk_size_t key = 0; key < 2; key++)
        for (nk_size_t half = 0; half < 2; half++)
            scores_f32x8[key][half] = _mm256_setzero_ps(), products_f32x8[key][half] = _mm256_setzero_ps();
    for (nk_size_t channel = 0; channel < depth; channel++) {
        __m256 const query0_f32x8 = _mm256_loadu_ps(queries_transposed + channel * rows);
        __m256 const query1_f32x8 = _mm256_loadu_ps(queries_transposed + channel * rows + 8);
        __m256 const gradient0_f32x8 = _mm256_loadu_ps(gradients_transposed + channel * rows);
        __m256 const gradient1_f32x8 = _mm256_loadu_ps(gradients_transposed + channel * rows + 8);
        for (nk_size_t key = 0; key < 2; key++) {
            __m256 const key_f32x8 = _mm256_broadcast_ss(key_rows[key] + channel);
            __m256 const value_f32x8 = _mm256_broadcast_ss(value_rows[key] + channel);
            scores_f32x8[key][0] = _mm256_fmadd_ps(key_f32x8, query0_f32x8, scores_f32x8[key][0]);
            scores_f32x8[key][1] = _mm256_fmadd_ps(key_f32x8, query1_f32x8, scores_f32x8[key][1]);
            products_f32x8[key][0] = _mm256_fmadd_ps(value_f32x8, gradient0_f32x8, products_f32x8[key][0]);
            products_f32x8[key][1] = _mm256_fmadd_ps(value_f32x8, gradient1_f32x8, products_f32x8[key][1]);
        }
    }
    __m256 const scale_f32x8 = _mm256_set1_ps(scale), scale2_f32x8 = _mm256_set1_ps(scale2);
    for (nk_size_t key = 0; key < 2; key++) {
        __m256i const position_i32x8 = _mm256_set1_epi32((int)(tile_first + key));
        for (nk_size_t half = 0; half < 2; half++) {
            __m256i const begin_i32x8 = _mm256_loadu_si256((__m256i const *)(visible_begin + half * 8));
            __m256i const end_i32x8 = _mm256_loadu_si256((__m256i const *)(visible_end + half * 8));
            __m256 const visible_f32x8 = _mm256_castsi256_ps(_mm256_andnot_si256(
                _mm256_cmpgt_epi32(begin_i32x8, position_i32x8), _mm256_cmpgt_epi32(end_i32x8, position_i32x8)));
            __m256 const weight_f32x8 = _mm256_and_ps(
                visible_f32x8, nk_exp2_f32x8_haswell_(_mm256_fmsub_ps(scores_f32x8[key][half], scale2_f32x8,
                                                                      _mm256_loadu_ps(log_sum_exp2 + half * 8))));
            __m256 const score_gradient_f32x8 = nk_attention_backward_recenter_f32x8_haswell_(
                _mm256_and_ps(
                    visible_f32x8,
                    _mm256_mul_ps(_mm256_mul_ps(weight_f32x8, _mm256_sub_ps(products_f32x8[key][half],
                                                                            _mm256_loadu_ps(row_dots + half * 8))),
                                  scale_f32x8)),
                weight_f32x8, gradient_rows + half * 8 * depth_padded, depth_padded, value_rows[key],
                output_rows + half * 8, depth, scale);
            _mm256_storeu_ps(weights + key * rows + half * 8, weight_f32x8);
            if (key < tile_live)
                _mm256_storeu_ps(score_gradients + (tile_first - key_first + key) * rows + half * 8,
                                 score_gradient_f32x8);
        }
    }
    nk_f32_t const *tile_score_gradients = score_gradients + (tile_first - key_first) * rows;
    // Dead keys read their own zero weights, so no path reads memory this call did not write
    nk_f32_t const *gradient_strips[2];
    for (nk_size_t key = 0; key < 2; key++)
        gradient_strips[key] = key < tile_live ? tile_score_gradients + key * rows : weights + key * rows;
    int const masked = !finite_rows && !nk_attention_backward_covered_serial_(visible_begin, visible_end, live_rows,
                                                                              tile_first, tile_first + tile_live);
    __m256i const none_i32x8 = _mm256_setzero_si256();
    for (nk_size_t channel = 0; channel < depth_padded; channel += 16) {
        __m256i const channel0_i32x8 = nk_attention_channel_mask_haswell_(channel, depth);
        __m256i const channel1_i32x8 = nk_attention_channel_mask_haswell_(channel + 8, depth);
        nk_size_t const high_offset = channel + 8 < depth ? 8 : 0;
        int const second_padded = channel + 8 < depth_padded;
        __m256 value_gradients_f32x8[2][2], key_gradients_f32x8[2][2];
        for (nk_size_t key = 0; key < 2; key++) {
            // A dead key reads nothing through a zero mask at the last live key's rows
            nk_size_t const live_key = key < tile_live ? key : tile_live - 1;
            nk_f32_t const *value_row = value_gradient_rows + (tile_first + live_key) * gradient_stride_floats +
                                        channel;
            nk_f32_t const *key_row = key_gradient_rows + (tile_first + live_key) * gradient_stride_floats + channel;
            __m256i const live0_i32x8 = key < tile_live ? channel0_i32x8 : none_i32x8;
            __m256i const live1_i32x8 = key < tile_live ? channel1_i32x8 : none_i32x8;
            value_gradients_f32x8[key][0] = _mm256_maskload_ps(value_row, live0_i32x8);
            value_gradients_f32x8[key][1] = _mm256_maskload_ps(value_row + high_offset, live1_i32x8);
            key_gradients_f32x8[key][0] = _mm256_maskload_ps(key_row, live0_i32x8);
            key_gradients_f32x8[key][1] = _mm256_maskload_ps(key_row + high_offset, live1_i32x8);
        }
        for (nk_size_t row = 0; masked && row < live_rows; row++) {
            nk_f32_t const *gradient_row = gradient_rows + row * depth_padded + channel;
            nk_f32_t const *query_row = query_rows + row * depth_padded + channel;
            __m256 const gradient0_f32x8 = _mm256_loadu_ps(gradient_row);
            __m256 const gradient1_f32x8 = second_padded ? _mm256_loadu_ps(gradient_row + 8) : _mm256_setzero_ps();
            __m256 const query0_f32x8 = _mm256_loadu_ps(query_row);
            __m256 const query1_f32x8 = second_padded ? _mm256_loadu_ps(query_row + 8) : _mm256_setzero_ps();
            for (nk_size_t key = 0; key < tile_live; key++) {
                nk_i32_t const position = (nk_i32_t)(tile_first + key);
                if (position < visible_begin[row] || position >= visible_end[row]) continue;
                __m256 const weight_f32x8 = _mm256_broadcast_ss(weights + key * rows + row);
                __m256 const score_gradient_f32x8 = _mm256_broadcast_ss(gradient_strips[key] + row);
                value_gradients_f32x8[key][0] = _mm256_fmadd_ps(weight_f32x8, gradient0_f32x8,
                                                                value_gradients_f32x8[key][0]);
                value_gradients_f32x8[key][1] = _mm256_fmadd_ps(weight_f32x8, gradient1_f32x8,
                                                                value_gradients_f32x8[key][1]);
                key_gradients_f32x8[key][0] = _mm256_fmadd_ps(score_gradient_f32x8, query0_f32x8,
                                                              key_gradients_f32x8[key][0]);
                key_gradients_f32x8[key][1] = _mm256_fmadd_ps(score_gradient_f32x8, query1_f32x8,
                                                              key_gradients_f32x8[key][1]);
            }
        }
        for (nk_size_t row = 0; !masked && row < live_rows; row++) {
            nk_f32_t const *gradient_row = gradient_rows + row * depth_padded + channel;
            nk_f32_t const *query_row = query_rows + row * depth_padded + channel;
            __m256 const gradient0_f32x8 = _mm256_loadu_ps(gradient_row);
            __m256 const gradient1_f32x8 = second_padded ? _mm256_loadu_ps(gradient_row + 8) : _mm256_setzero_ps();
            __m256 const query0_f32x8 = _mm256_loadu_ps(query_row);
            __m256 const query1_f32x8 = second_padded ? _mm256_loadu_ps(query_row + 8) : _mm256_setzero_ps();
            for (nk_size_t key = 0; key < 2; key++) {
                __m256 const weight_f32x8 = _mm256_broadcast_ss(weights + key * rows + row);
                __m256 const score_gradient_f32x8 = _mm256_broadcast_ss(gradient_strips[key] + row);
                value_gradients_f32x8[key][0] = _mm256_fmadd_ps(weight_f32x8, gradient0_f32x8,
                                                                value_gradients_f32x8[key][0]);
                value_gradients_f32x8[key][1] = _mm256_fmadd_ps(weight_f32x8, gradient1_f32x8,
                                                                value_gradients_f32x8[key][1]);
                key_gradients_f32x8[key][0] = _mm256_fmadd_ps(score_gradient_f32x8, query0_f32x8,
                                                              key_gradients_f32x8[key][0]);
                key_gradients_f32x8[key][1] = _mm256_fmadd_ps(score_gradient_f32x8, query1_f32x8,
                                                              key_gradients_f32x8[key][1]);
            }
        }
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_f32_t *value_row = value_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            nk_f32_t *key_row = key_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            _mm256_maskstore_ps(value_row, channel0_i32x8, value_gradients_f32x8[key][0]);
            _mm256_maskstore_ps(value_row + high_offset, channel1_i32x8, value_gradients_f32x8[key][1]);
            _mm256_maskstore_ps(key_row, channel0_i32x8, key_gradients_f32x8[key][0]);
            _mm256_maskstore_ps(key_row + high_offset, channel1_i32x8, key_gradients_f32x8[key][1]);
        }
    }
}

/** dQ of four block rows over keys @p range_begin up to @p range_end: the staged score gradients,
 *  one broadcast per row and key, times F32 key rows, 16 channels at a time. Unless @p finite_keys,
 *  a row adds only the keys it sees wherever one of the four misses some. */
NUMKONG_INLINE void nk_attention_backward_queries_f32x8x2_haswell_(
    nk_f32_t const *keys, nk_size_t row_values, nk_size_t key_first, nk_size_t range_begin, nk_size_t range_end,
    nk_size_t depth, nk_f32_t const *score_gradients, nk_size_t first_row, nk_f32_t *const query_gradient_rows[4],
    nk_i32_t const *visible_begin, nk_i32_t const *visible_end, int finite_keys) {
    nk_size_t const rows = nk_attention_backward_rows_haswell_k;
    nk_f32_t *live_row = 0;
    int masked = 0;
    for (nk_size_t row = 0; row < 4; row++) {
        if (!query_gradient_rows[row]) continue;
        live_row = query_gradient_rows[row];
        masked |= !finite_keys &&
                  (visible_begin[row] > (nk_i32_t)range_begin || visible_end[row] < (nk_i32_t)range_end);
    }
    if (!live_row) return;
    for (nk_size_t channel = 0; channel < depth; channel += 16) {
        __m256i const channel_i32x8[2] = {nk_attention_channel_mask_haswell_(channel, depth),
                                          nk_attention_channel_mask_haswell_(channel + 8, depth)};
        nk_size_t const part_offsets[2] = {0, channel + 8 < depth ? (nk_size_t)8 : (nk_size_t)0};
        __m256i cell_i32x8[8];
        nk_f32_t *cell_rows[8];
        __m256 accumulators_f32x8[8];
        // Dead rows read and write nothing through a zero mask over a live row
        for (nk_size_t cell = 0; cell < 8; cell++) {
            nk_f32_t *row = query_gradient_rows[cell / 2];
            cell_i32x8[cell] = row ? channel_i32x8[cell % 2] : _mm256_setzero_si256();
            cell_rows[cell] = (row ? row : live_row) + channel + part_offsets[cell % 2];
            accumulators_f32x8[cell] = _mm256_maskload_ps(cell_rows[cell], cell_i32x8[cell]);
        }
        for (nk_size_t position = range_begin; position < range_end; position++) {
            nk_f32_t const *key_row = keys + (position - key_first) * row_values + channel;
            nk_f32_t const *gradients = score_gradients + (position - key_first) * rows + first_row;
            __m256 const keys_f32x8[2] = {_mm256_maskload_ps(key_row, channel_i32x8[0]),
                                          _mm256_maskload_ps(key_row + part_offsets[1], channel_i32x8[1])};
            for (nk_size_t cell = 0; !masked && cell < 8; cell++)
                accumulators_f32x8[cell] = _mm256_fmadd_ps(_mm256_broadcast_ss(gradients + cell / 2),
                                                           keys_f32x8[cell % 2], accumulators_f32x8[cell]);
            for (nk_size_t cell = 0; masked && cell < 8; cell++)
                accumulators_f32x8[cell] = (nk_i32_t)position < visible_begin[cell / 2] ||
                                                   (nk_i32_t)position >= visible_end[cell / 2]
                                               ? accumulators_f32x8[cell]
                                               : _mm256_fmadd_ps(_mm256_broadcast_ss(gradients + cell / 2),
                                                                 keys_f32x8[cell % 2], accumulators_f32x8[cell]);
        }
        for (nk_size_t cell = 0; cell < 8; cell++)
            _mm256_maskstore_ps(cell_rows[cell], cell_i32x8[cell], accumulators_f32x8[cell]);
    }
}

/** Transposes the block's padded F32 rows, @p depth_padded apart, into @p transposed. */
NUMKONG_INLINE void nk_attention_backward_transpose_f32_haswell_(nk_f32_t const *rows_values, nk_size_t depth_padded,
                                                                 nk_f32_t *transposed) {
    nk_size_t const rows = nk_attention_backward_rows_haswell_k;
    for (nk_size_t group = 0; group < rows; group += 8)
        for (nk_size_t channel = 0; channel < depth_padded; channel += 8) {
            __m256 lanes_f32x8[8];
            for (nk_size_t row = 0; row < 8; row++)
                lanes_f32x8[row] = _mm256_loadu_ps(rows_values + (group + row) * depth_padded + channel);
            nk_dots_transpose_b32x8x8_haswell_(lanes_f32x8);
            for (nk_size_t lane = 0; lane < 8; lane++)
                _mm256_storeu_ps(transposed + (channel + lane) * rows + group, lanes_f32x8[lane]);
        }
}

/** Stages one block row: its dO and Q as padded F32 rows, returning D = dO · O over @p depth. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_row_f32_haswell_(nk_f32_t const *output_gradient_row,
                                                               nk_f32_t const *output_row, nk_bf16_t const *query_row,
                                                               nk_size_t depth, nk_f32_t *gradient_staged,
                                                               nk_f32_t *query_staged) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    __m256 dot_f32x8 = _mm256_setzero_ps();
    for (nk_size_t channel = 0; channel < depth_padded; channel += 8) {
        __m256i const channel_i32x8 = nk_attention_channel_mask_haswell_(channel, depth);
        __m256 const gradient_f32x8 = _mm256_maskload_ps(output_gradient_row + channel, channel_i32x8);
        dot_f32x8 = _mm256_fmadd_ps(gradient_f32x8, _mm256_maskload_ps(output_row + channel, channel_i32x8), dot_f32x8);
        _mm256_storeu_ps(gradient_staged + channel, gradient_f32x8);
    }
    nk_attention_widen_bf16_haswell_(query_row, query_staged, depth, depth_padded);
    return nk_reduce_add_f32x8_haswell_(dot_f32x8);
}

/**
 *  @brief BF16 attention backward of task @p task_index over keys @p key_begin up to @p key_end on
 *      AVX2, whose F32 rows start at @p keys and @p values, @p row_values apart.
 *
 *  Skylake's block order with 16-row blocks and two-key tiles: Sᵀ and dPᵀ broadcast key and value
 *  channels over transposed Q and dO, dV and dK add over the block's rows, and dQ adds over the
 *  staged score gradients of the whole range.
 */
NUMKONG_INLINE void nk_attention_backward_keys_f32_haswell_(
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
    nk_size_t const rows = nk_attention_backward_rows_haswell_k, depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_f32_t *queries_transposed = scratch, *gradients_transposed = queries_transposed + depth_padded * rows;
    nk_f32_t *query_rows = gradients_transposed + depth_padded * rows,
             *gradient_rows = query_rows + rows * depth_padded;
    nk_f32_t *weights = gradient_rows + rows * depth_padded;
    nk_f32_t *score_gradients = weights + nk_attention_backward_keys_haswell_k * rows;
    nk_f32_t *log_sum_exp2 = score_gradients + nk_attention_panel_haswell_k * rows, *row_dots = log_sum_exp2 + rows;
    nk_i32_t *visible_begin = (nk_i32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_size_t const block_rows_total = head_group_size * row_count;
    int const finite_keys = nk_attention_backward_finite_f32_haswell_(keys, (key_end - key_begin) * row_values);
    for (nk_size_t block_first = 0; block_first < block_rows_total; block_first += rows) {
        nk_size_t const live_rows = block_rows_total - block_first < rows ? block_rows_total - block_first : rows;
        nk_size_t range_begin = key_end, range_end = key_begin;
        nk_f32_t *query_gradient_rows[nk_attention_backward_rows_haswell_k];
        nk_f32_t const *output_rows[nk_attention_backward_rows_haswell_k];
        for (nk_size_t row = 0; row < rows; row++) {
            nk_f32_t *query_row = query_rows + row * depth_padded, *gradient_row = gradient_rows + row * depth_padded;
            nk_size_t visible_first = 0, visible_last = 0;
            query_gradient_rows[row] = 0, output_rows[row] = 0;
            row_dots[row] = 0, log_sum_exp2[row] = 0;
            visible_begin[row] = 0, visible_end[row] = 0;
            nk_size_t const flat = block_first + row, row_index = flat % row_count;
            nk_size_t const head_index = key_value_head_index * head_group_size + flat / row_count;
            nk_size_t const token = query_offsets[segment_index] + row_index;
            nk_size_t const first_output = token * output_stride_floats + head_index * depth;
            if (row < live_rows)
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &visible_first,
                                            &visible_last);
            if (visible_first < key_begin) visible_first = key_begin;
            if (visible_last > key_end) visible_last = key_end;
            // Rows that see no key of the range stay zero and never touch their dQ
            if (visible_first >= visible_last) {
                nk_attention_backward_zero_row_haswell_(query_row, depth_padded),
                    nk_attention_backward_zero_row_haswell_(gradient_row, depth_padded);
                continue;
            }
            row_dots[row] = nk_attention_backward_row_f32_haswell_(
                output_gradient + first_output, output + first_output,
                (nk_bf16_t const *)nk_advance_bytes_const_(queries, token * query_stride) + head_index * depth, depth,
                gradient_row, query_row);
            log_sum_exp2[row] = log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_;
            query_gradient_rows[row] = query_gradient + token * query_gradient_stride_floats + head_index * depth;
            output_rows[row] = output + first_output;
            if (visible_first < range_begin) range_begin = visible_first;
            if (visible_last > range_end) range_end = visible_last;
            visible_begin[row] = (nk_i32_t)visible_first, visible_end[row] = (nk_i32_t)visible_last;
        }
        nk_attention_backward_transpose_f32_haswell_(query_rows, depth_padded, queries_transposed);
        nk_attention_backward_transpose_f32_haswell_(gradient_rows, depth_padded, gradients_transposed);
        if (range_begin >= range_end) continue;
        int const finite_rows = nk_attention_backward_finite_f32_haswell_(query_rows, 2 * rows * depth_padded);
        for (nk_size_t tile_first = range_begin; tile_first < range_end;
             tile_first += nk_attention_backward_keys_haswell_k) {
            nk_size_t const tile_live = range_end - tile_first < nk_attention_backward_keys_haswell_k
                                            ? range_end - tile_first
                                            : nk_attention_backward_keys_haswell_k;
            nk_attention_backward_tile_f32x8x2_haswell_(
                keys, values, row_values, tile_first, tile_live, key_begin, depth, live_rows, queries_transposed,
                gradients_transposed, query_rows, gradient_rows, log_sum_exp2, row_dots, visible_begin, visible_end,
                output_rows, scale, scale2, weights, score_gradients, key_gradient + first_gradient,
                value_gradient + first_gradient, gradient_stride_floats, finite_rows);
        }
        for (nk_size_t row = 0; row < live_rows; row += 4) {
            nk_f32_t *const four_rows[4] = {query_gradient_rows[row], query_gradient_rows[row + 1],
                                            query_gradient_rows[row + 2], query_gradient_rows[row + 3]};
            nk_attention_backward_queries_f32x8x2_haswell_(keys, row_values, key_begin, range_begin, range_end, depth,
                                                           score_gradients, row, four_rows, visible_begin + row,
                                                           visible_end + row, finite_keys);
        }
    }
}

/** Unpacks each panel below the depth limit into padded F32 rows, or reads the pack's own F32 rows
 *  past it, and runs the AVX2 backward over them. */
NUMKONG_INLINE void nk_attention_backward_bf16_haswell_(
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
    int const unpacks = depth <= nk_attention_max_depth_haswell_k;
    nk_size_t const row_values = unpacks ? nk_size_round_up_to_multiple_(depth, 8) : depth;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_haswell_k * row_values;
    nk_f32_t *scratch = unpacks ? values + nk_attention_panel_haswell_k * row_values : rows;
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const head_bytes = slot_positions * row_values * (unpacks ? sizeof(nk_bf16_t) : sizeof(nk_f32_t));
        nk_byte_t const *keys_head = payload_base + payload_offsets[segment_index] +
                                     task_index % key_value_head_count * head_bytes;
        nk_byte_t const *values_head = keys_head + key_value_head_count * head_bytes;
        nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
        nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
        nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats +
                                         task_index % key_value_head_count * depth;
        nk_size_t const group_values = head_count / key_value_head_count * depth;
        for (nk_size_t position = 0; position < key_lengths[segment_index]; position++) {
            nk_attention_backward_zero_row_haswell_(key_gradient + first_gradient + position * gradient_stride_floats,
                                                    depth);
            nk_attention_backward_zero_row_haswell_(value_gradient + first_gradient + position * gradient_stride_floats,
                                                    depth);
        }
        for (nk_size_t token = query_offsets[segment_index]; token < query_offsets[segment_index + 1]; token++)
            nk_attention_backward_zero_row_haswell_(query_gradient + token * query_gradient_stride_floats +
                                                        task_index % key_value_head_count * group_values,
                                                    group_values);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index];
             key_begin += nk_attention_panel_haswell_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_haswell_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_haswell_k;
            if (unpacks)
                nk_attention_unpack_bf16_haswell_(keys_head, values_head, depth, key_begin, key_end, keys, values);
            else keys = (nk_f32_t *)keys_head + key_begin * depth, values = (nk_f32_t *)values_head + key_begin * depth;
            nk_attention_backward_keys_f32_haswell_(queries, key_value_packed, keys, values, row_values, output,
                                                    output_gradient, log_sum_exp, query_gradient, key_gradient,
                                                    value_gradient, head_count, depth, query_offsets, query_stride,
                                                    output_stride, query_gradient_stride, key_value_gradient_stride,
                                                    scale, band, task_index, key_begin, key_end, scratch);
        }
    }
}

/** E4M3 attention core over raw-encoded planes: per query row, panel-flash with an exact online
 *  correction; scores keep four KV rows in flight, widening in-loop. */
NUMKONG_INLINE void nk_attention_packed_e4m3_haswell_(                                               //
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
    nk_size_t const panel_width = nk_attention_panel_haswell_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_max_depth_haswell_k];
    nk_align_(64) nk_f32_t output_row[nk_attention_max_depth_haswell_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_haswell_k];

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
                nk_attention_widen_e4m3_haswell_((char const *)queries + (query_first + row_idx) * query_stride +
                                                     head_idx * depth * sizeof(nk_e4m3_t),
                                                 query_row, depth, depth_padded);
                nk_attention_zero_row_haswell_(output_row, depth_padded);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_e4m3_haswell_(query_row, scores,
                                                            keys_plane + panel_start * plane_row_bytes, panel_length,
                                                            depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_haswell_(scores, panel_length, scale2,
                                                                                    &running_max2, &running_sum);
                    nk_attention_scale_row_haswell_(output_row, depth_padded, correction);
                    nk_attention_weighted_sum_e4m3_haswell_(output_row, scores,
                                                            values_plane + panel_start * plane_row_bytes, panel_length,
                                                            depth_padded, plane_row_bytes);
                }

                nk_size_t const token = query_first + row_idx;
                nk_attention_store_row_haswell_(output + token * output_stride_floats + head_idx * depth, output_row,
                                                depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
}

/** Register 8×8 transpose of 16-bit elements (128-bit hierarchical unpack). Given 8 rows (each 8
 *  words), returns the 8 columns. Used at pack time to turn 8 position rows into the drain-free K
 *  tiles: each column is one depth pair (two channels) of eight KV positions. The 128-bit unpacks
 *  never cross lanes, so the columns emerge in natural pair order. */
NUMKONG_INLINE void nk_attention_transpose_i16x8x8_haswell_(__m128i const rows_i16x8[8], __m128i columns_i16x8[8]) {
    __m128i const stage01_low_i16x8 = _mm_unpacklo_epi16(rows_i16x8[0], rows_i16x8[1]);
    __m128i const stage23_low_i16x8 = _mm_unpacklo_epi16(rows_i16x8[2], rows_i16x8[3]);
    __m128i const stage45_low_i16x8 = _mm_unpacklo_epi16(rows_i16x8[4], rows_i16x8[5]);
    __m128i const stage67_low_i16x8 = _mm_unpacklo_epi16(rows_i16x8[6], rows_i16x8[7]);
    __m128i const stage01_high_i16x8 = _mm_unpackhi_epi16(rows_i16x8[0], rows_i16x8[1]);
    __m128i const stage23_high_i16x8 = _mm_unpackhi_epi16(rows_i16x8[2], rows_i16x8[3]);
    __m128i const stage45_high_i16x8 = _mm_unpackhi_epi16(rows_i16x8[4], rows_i16x8[5]);
    __m128i const stage67_high_i16x8 = _mm_unpackhi_epi16(rows_i16x8[6], rows_i16x8[7]);
    __m128i const quad0123_ll_i16x8 = _mm_unpacklo_epi32(stage01_low_i16x8, stage23_low_i16x8);
    __m128i const quad4567_ll_i16x8 = _mm_unpacklo_epi32(stage45_low_i16x8, stage67_low_i16x8);
    __m128i const quad0123_lh_i16x8 = _mm_unpackhi_epi32(stage01_low_i16x8, stage23_low_i16x8);
    __m128i const quad4567_lh_i16x8 = _mm_unpackhi_epi32(stage45_low_i16x8, stage67_low_i16x8);
    __m128i const quad0123_hl_i16x8 = _mm_unpacklo_epi32(stage01_high_i16x8, stage23_high_i16x8);
    __m128i const quad4567_hl_i16x8 = _mm_unpacklo_epi32(stage45_high_i16x8, stage67_high_i16x8);
    __m128i const quad0123_hh_i16x8 = _mm_unpackhi_epi32(stage01_high_i16x8, stage23_high_i16x8);
    __m128i const quad4567_hh_i16x8 = _mm_unpackhi_epi32(stage45_high_i16x8, stage67_high_i16x8);
    columns_i16x8[0] = _mm_unpacklo_epi64(quad0123_ll_i16x8, quad4567_ll_i16x8);
    columns_i16x8[1] = _mm_unpackhi_epi64(quad0123_ll_i16x8, quad4567_ll_i16x8);
    columns_i16x8[2] = _mm_unpacklo_epi64(quad0123_lh_i16x8, quad4567_lh_i16x8);
    columns_i16x8[3] = _mm_unpackhi_epi64(quad0123_lh_i16x8, quad4567_lh_i16x8);
    columns_i16x8[4] = _mm_unpacklo_epi64(quad0123_hl_i16x8, quad4567_hl_i16x8);
    columns_i16x8[5] = _mm_unpackhi_epi64(quad0123_hl_i16x8, quad4567_hl_i16x8);
    columns_i16x8[6] = _mm_unpacklo_epi64(quad0123_hh_i16x8, quad4567_hh_i16x8);
    columns_i16x8[7] = _mm_unpackhi_epi64(quad0123_hh_i16x8, quad4567_hh_i16x8);
}

/**
 *  @brief Drain-free exact I32 scores for a query block over one panel.
 *
 *  K is packed in tiles of 8 positions, each holding depth pairs of 8 lanes by 2 channels, so a
 *  128-bit load widened to I16 holds two channels of eight KV positions — one score per lane. Each
 *  query's two channels broadcast as one dword and one VPMADDWD advances eight KV positions by two
 *  channels; accumulating over the depth pairs leaves eight exact scores per lane with no
 *  transpose. Eight queries share each K load. Writes a @b [block_rows,panel] score block, rows
 *  @c nk_attention_panel_haswell_k apart.
 */
NUMKONG_INLINE void nk_attention_score_block_i8_haswell_(nk_i16_t const *queries_i16, nk_size_t block_rows,
                                                         char const *keys_plane, nk_size_t panel_start,
                                                         nk_size_t panel_length, nk_size_t depth_padded,
                                                         nk_i32_t *scores) {
    nk_size_t const depth_pairs = depth_padded / 2;
    nk_size_t const tile_first = panel_start / 8;
    nk_size_t const tile_count = (panel_length + 7) / 8;
    for (nk_size_t tile_idx = 0; tile_idx < tile_count; tile_idx++) {
        __m256i accumulators_i32x8[8];
        for (nk_size_t query_idx = 0; query_idx < 8; query_idx++)
            accumulators_i32x8[query_idx] = _mm256_setzero_si256();
        char const *keys_tile = keys_plane + (tile_first + tile_idx) * depth_pairs * 16;
        for (nk_size_t pair_idx = 0; pair_idx < depth_pairs; pair_idx++) {
            __m256i const keys_i16x16 = _mm256_cvtepi8_epi16(
                _mm_loadu_si128((__m128i const *)(keys_tile + pair_idx * 16)));
            for (nk_size_t query_idx = 0; query_idx < block_rows; query_idx++) {
                __m256i const query_pair_i16x16 = _mm256_broadcastd_epi32(
                    _mm_loadu_si32(queries_i16 + query_idx * nk_attention_max_depth_haswell_k + pair_idx * 2));
                accumulators_i32x8[query_idx] = _mm256_add_epi32(accumulators_i32x8[query_idx],
                                                                 _mm256_madd_epi16(query_pair_i16x16, keys_i16x16));
            }
        }
        for (nk_size_t query_idx = 0; query_idx < block_rows; query_idx++)
            _mm256_storeu_si256((__m256i *)(scores + query_idx * nk_attention_panel_haswell_k + tile_idx * 8),
                                accumulators_i32x8[query_idx]);
    }
}

/** Streaming base-2 softmax over one panel for a single query row, entirely in integer arithmetic:
 *  the row max is an exact @c _mm256_max_epi32 over live columns, weights come from the integer
 *  i-exp over (score − max) · scale₂ in Q15, and the weight sum accumulates in I32. Only the online
 *  correction 2^((m_old − m_new) · scale₂) stays in F32. Returns that correction. */
NUMKONG_INLINE nk_f32_t nk_attention_softmax_panel_i8_haswell_(nk_i32_t const *scores, nk_size_t panel_length,
                                                               nk_f32_t scale2, nk_i32_t scale_fixed,
                                                               nk_i32_t delta_floor, nk_i32_t *running_max,
                                                               nk_f32_t *running_sum, nk_u8_t *weights) {
    __m256i max_i32x8 = _mm256_set1_epi32(NUMKONG_I32_MIN);
    nk_size_t position_idx = 0;
    for (; position_idx + 8 <= panel_length; position_idx += 8)
        max_i32x8 = _mm256_max_epi32(max_i32x8, _mm256_loadu_si256((__m256i const *)(scores + position_idx)));
    nk_i32_t panel_max = nk_reduce_max_i32x8_haswell_(max_i32x8);
    for (; position_idx < panel_length; position_idx++)
        if (scores[position_idx] > panel_max) panel_max = scores[position_idx];
    nk_i32_t const new_max = *running_max > panel_max ? *running_max : panel_max;
    nk_f32_t const correction = _mm256_cvtss_f32(
        nk_exp2_f32x8_haswell_(_mm256_set1_ps(((nk_f32_t)*running_max - (nk_f32_t)new_max) * scale2)));
    *running_max = new_max;

    __m256i const new_max_i32x8 = _mm256_set1_epi32(new_max);
    __m256i const scale_fixed_i32x8 = _mm256_set1_epi32(scale_fixed);
    __m256i const delta_floor_i32x8 = _mm256_set1_epi32(delta_floor);
    __m128i const zero_u8x16 = _mm_setzero_si128();
    __m256i sum_i32x8 = _mm256_setzero_si256();
    __m256i sum2_i32x8 = _mm256_setzero_si256();
    position_idx = 0;
    // Two independent 8-lane groups per iteration keep the vpmulld-heavy i-exp chains off each other's
    // critical path (port-0 latency hiding); a trailing single group + masked tail follow unchanged.
    for (; position_idx + 16 <= panel_length; position_idx += 16) {
        __m256i const delta0_i32x8 = _mm256_max_epi32(
            _mm256_sub_epi32(_mm256_loadu_si256((__m256i const *)(scores + position_idx)), new_max_i32x8),
            delta_floor_i32x8);
        __m256i const delta1_i32x8 = _mm256_max_epi32(
            _mm256_sub_epi32(_mm256_loadu_si256((__m256i const *)(scores + position_idx + 8)), new_max_i32x8),
            delta_floor_i32x8);
        __m256i const weight0_i32x8 = nk_exp2_u8_i32x8_haswell_(_mm256_mullo_epi32(delta0_i32x8, scale_fixed_i32x8));
        __m256i const weight1_i32x8 = nk_exp2_u8_i32x8_haswell_(_mm256_mullo_epi32(delta1_i32x8, scale_fixed_i32x8));
        sum_i32x8 = _mm256_add_epi32(sum_i32x8, weight0_i32x8);
        sum2_i32x8 = _mm256_add_epi32(sum2_i32x8, weight1_i32x8);
        __m128i const weight0_i16x8 = _mm_packus_epi32(_mm256_castsi256_si128(weight0_i32x8),
                                                       _mm256_extracti128_si256(weight0_i32x8, 1));
        _mm_storel_epi64((__m128i *)(weights + position_idx), _mm_packus_epi16(weight0_i16x8, zero_u8x16));
        __m128i const weight1_i16x8 = _mm_packus_epi32(_mm256_castsi256_si128(weight1_i32x8),
                                                       _mm256_extracti128_si256(weight1_i32x8, 1));
        _mm_storel_epi64((__m128i *)(weights + position_idx + 8), _mm_packus_epi16(weight1_i16x8, zero_u8x16));
    }
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, sum2_i32x8);
    for (; position_idx + 8 <= panel_length; position_idx += 8) {
        __m256i const delta_i32x8 = _mm256_max_epi32(
            _mm256_sub_epi32(_mm256_loadu_si256((__m256i const *)(scores + position_idx)), new_max_i32x8),
            delta_floor_i32x8);
        __m256i const weight_i32x8 = nk_exp2_u8_i32x8_haswell_(_mm256_mullo_epi32(delta_i32x8, scale_fixed_i32x8));
        sum_i32x8 = _mm256_add_epi32(sum_i32x8, weight_i32x8);
        __m128i const weight_i16x8 = _mm_packus_epi32(_mm256_castsi256_si128(weight_i32x8),
                                                      _mm256_extracti128_si256(weight_i32x8, 1));
        _mm_storel_epi64((__m128i *)(weights + position_idx), _mm_packus_epi16(weight_i16x8, zero_u8x16));
    }
    if (position_idx < panel_length) { // masked tail: padded lanes forced to a zero weight
        __m256i const lane_index_i32x8 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i const tail_mask_i32x8 = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)(panel_length - position_idx)),
                                                           lane_index_i32x8);
        __m256i const scores_i32x8 = _mm256_maskload_epi32((int const *)(scores + position_idx), tail_mask_i32x8);
        __m256i const delta_i32x8 = _mm256_max_epi32(_mm256_sub_epi32(scores_i32x8, new_max_i32x8), delta_floor_i32x8);
        __m256i weight_i32x8 = nk_exp2_u8_i32x8_haswell_(_mm256_mullo_epi32(delta_i32x8, scale_fixed_i32x8));
        weight_i32x8 = _mm256_and_si256(weight_i32x8, tail_mask_i32x8);
        sum_i32x8 = _mm256_add_epi32(sum_i32x8, weight_i32x8);
        __m128i const weight_i16x8 = _mm_packus_epi32(_mm256_castsi256_si128(weight_i32x8),
                                                      _mm256_extracti128_si256(weight_i32x8, 1));
        _mm_storel_epi64((__m128i *)(weights + position_idx), _mm_packus_epi16(weight_i16x8, zero_u8x16));
    }
    *running_sum = *running_sum * correction + (nk_f32_t)nk_reduce_add_i32x8_haswell_(sum_i32x8);
    return correction;
}

/** O = O · correction + Σ w̃ · widened V-row for one query row over one panel; V stays token-major
 *  and widens on the fly, exact-zero weights skipped like the serial reference. The skip is
 *  load-bearing here: this P × V is a scalar-broadcast FP FMA per position, and U8 softmax weights
 *  are sparse, most positions quantizing to zero, so the full dense sweep would run ~3× slower. */
NUMKONG_INLINE void nk_attention_weighted_sum_panel_i8_haswell_(nk_u8_t const *weights, char const *values_plane,
                                                                nk_size_t panel_start, nk_size_t panel_length,
                                                                nk_size_t depth_padded, nk_f32_t correction,
                                                                nk_f32_t *output_row) {
    __m256 const correction_f32x8 = _mm256_set1_ps(correction);
    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
        _mm256_store_ps(output_row + channel_idx,
                        _mm256_mul_ps(_mm256_load_ps(output_row + channel_idx), correction_f32x8));
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        nk_u8_t const weight_u8 = weights[position_idx];
        if (weight_u8 == 0) continue; // sparse U8 weights: skipping dead positions is the kernel's main lever
        __m256 const weight_f32x8 = _mm256_set1_ps((nk_f32_t)weight_u8);
        char const *values_row = values_plane + (panel_start + position_idx) * depth_padded;
        for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
            _mm256_store_ps(output_row + channel_idx,
                            _mm256_fmadd_ps(weight_f32x8,
                                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                                _mm_loadl_epi64((__m128i const *)(values_row + channel_idx)))),
                                            _mm256_load_ps(output_row + channel_idx)));
    }
}

/** I8 attention core: 8-row query blocks share each K panel, panels outside @p band are skipped,
 *  and rows of a panel the band's edge crosses softmax only their own visible slice. */
NUMKONG_INLINE void nk_attention_packed_i8_haswell_(                                                //
    nk_i8_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp,  //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                          //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, //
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
    nk_size_t const depth_padded16 = nk_size_round_up_to_multiple_(depth_padded, 16);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;                // softmax(x) = softmax₂(x · log₂e)
    nk_i32_t const scale_fixed = (nk_i32_t)(scale2 * 32768.0f + 0.5f); // Q15 scale for the integer exponential
    nk_i32_t const delta_floor = // the score delta below which every weight quantizes to zero (2^t · 255 + 0.5 < 1)
        scale_fixed > 0 ? -(nk_i32_t)((10u << 15) / (nk_u32_t)scale_fixed) - 1 : 0;
    nk_size_t const panel_width = nk_attention_panel_haswell_k;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_i16_t queries_i16[8 * nk_attention_max_depth_haswell_k];
    nk_align_(64) nk_f32_t output_rows[8 * nk_attention_max_depth_haswell_k];
    nk_align_(64) nk_i32_t scores[8 * nk_attention_panel_haswell_k];
    nk_align_(64) nk_u8_t weights[nk_attention_panel_haswell_k];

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
            nk_size_t const plane_bytes = nk_size_round_up_to_multiple_(slot_positions, 8) * depth_padded;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] +
                                     (head_idx / head_group_size) * plane_bytes;
            char const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            // Blocks keep the segment's 8-row grid, as panels start at each block's first keys.
            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t query_block = row_begin / 8 * 8; query_block < row_end; query_block += 8) {
                nk_size_t const block_rows = (query_block + 8 <= row_count) ? 8 : (row_count - query_block);
                // Widen up to eight query rows to I16; zero the block tail to keep scores harmless.
                for (nk_size_t block_row = 0; block_row < 8; block_row++) {
                    nk_i16_t *query_i16 = queries_i16 + block_row * nk_attention_max_depth_haswell_k;
                    nk_size_t channel_idx = 0;
                    if (block_row < block_rows) {
                        nk_i8_t const *query_row = (nk_i8_t const *)((char const *)queries +
                                                                     (query_first + query_block + block_row) *
                                                                         query_stride) +
                                                   head_idx * depth;
                        for (; channel_idx < depth; channel_idx++)
                            query_i16[channel_idx] = (nk_i16_t)query_row[channel_idx];
                    }
                    for (; channel_idx < depth_padded16; channel_idx++) query_i16[channel_idx] = 0;
                }
                for (nk_size_t block_row = 0; block_row < block_rows; block_row++)
                    for (nk_size_t channel_idx = 0; channel_idx < depth_padded; channel_idx += 8)
                        _mm256_store_ps(output_rows + block_row * nk_attention_max_depth_haswell_k + channel_idx,
                                        _mm256_setzero_ps());
                nk_i32_t running_max[8];
                nk_f32_t running_sum[8];
                nk_size_t key_begins[8], key_ends[8];
                nk_i64_t const block_position = first_position + (nk_i64_t)query_block;
                for (nk_size_t block_row = 0; block_row < block_rows; block_row++) {
                    running_max[block_row] = NUMKONG_I32_MIN;
                    running_sum[block_row] = 0;
                    nk_diagonal_band_row_range_(band, block_position + (nk_i64_t)block_row, position_count,
                                                &key_begins[block_row], &key_ends[block_row]);
                }
                nk_size_t const block_key_begin = key_begins[0] / 8 * 8, block_key_end = key_ends[block_rows - 1];

                // Row ranges grow monotonically, so the block spans the first begin to last end.
                for (nk_size_t panel_start = block_key_begin; panel_start < block_key_end; panel_start += panel_width) {
                    nk_size_t const panel_end = (panel_start + panel_width <= block_key_end) ? panel_start + panel_width
                                                                                             : block_key_end;
                    nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_(
                        band, block_position, block_rows, panel_start, panel_end - panel_start);
                    if (coverage == nk_diagonal_band_outside_k) continue;
                    nk_attention_score_block_i8_haswell_(queries_i16, block_rows, keys_plane, panel_start,
                                                         panel_end - panel_start, depth_padded, scores);
                    for (nk_size_t block_row = 0; block_row < block_rows; block_row++) {
                        nk_size_t visible_begin = panel_start, visible_end = panel_end;
                        if (coverage == nk_diagonal_band_crossing_k) {
                            if (key_begins[block_row] > visible_begin) visible_begin = key_begins[block_row];
                            if (key_ends[block_row] < visible_end) visible_end = key_ends[block_row];
                            if (visible_begin >= visible_end) continue; // running state unchanged
                        }
                        nk_f32_t const correction = nk_attention_softmax_panel_i8_haswell_(
                            scores + block_row * panel_width + (visible_begin - panel_start),
                            visible_end - visible_begin, scale2, scale_fixed, delta_floor, &running_max[block_row],
                            &running_sum[block_row], weights);
                        nk_attention_weighted_sum_panel_i8_haswell_(
                            weights, values_plane, visible_begin, visible_end - visible_begin, depth_padded, correction,
                            output_rows + block_row * nk_attention_max_depth_haswell_k);
                    }
                }

                for (nk_size_t block_row = 0; block_row < block_rows; block_row++) {
                    if (query_block + block_row < row_begin || query_block + block_row >= row_end) continue;
                    nk_f32_t const *output_row = output_rows + block_row * nk_attention_max_depth_haswell_k;
                    nk_f32_t const inverse_sum = running_sum[block_row] > 0 ? 1 / running_sum[block_row] : 0;
                    __m256 const inverse_sum_f32x8 = _mm256_set1_ps(inverse_sum);
                    nk_size_t const token = query_first + query_block + block_row;
                    nk_f32_t *destination = output + token * output_stride_floats + head_idx * depth;
                    nk_size_t channel_idx = 0;
                    for (; channel_idx + 8 <= depth; channel_idx += 8)
                        _mm256_storeu_ps(destination + channel_idx,
                                         _mm256_mul_ps(_mm256_load_ps(output_row + channel_idx), inverse_sum_f32x8));
                    for (; channel_idx < depth; channel_idx++)
                        destination[channel_idx] = output_row[channel_idx] * inverse_sum;
                    if (log_sum_exp)
                        log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(
                            (nk_f32_t)running_max[block_row] * scale2, running_sum[block_row] / 255.0f);
                }
            }
        }
    }
}

#if NUMKONG_TARGET_HASWELL
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_size_haswell_(key_value_head_count, depth, token_count, segment_count, sizeof(nk_bf16_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_haswell(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_haswell(nk_size_t key_value_head_count, nk_size_t depth,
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
    if (depth > nk_attention_max_depth_haswell_k)
        nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_haswell_k);
    else
        nk_attention_pack_bf16_haswell_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                        tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_bf16_t const *keys, nk_size_t key_stride,
                                                         nk_bf16_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_haswell_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_haswell_k)
        nk_attention_append_bf16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_bf16_haswell_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_haswell(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_haswell_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_haswell_k)
        nk_attention_packed_bf16_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
    else
        nk_attention_packed_bf16_haswell_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_haswell_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_haswell_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_bf16_haswell_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                        key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                        output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                        tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_haswell_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_size_haswell_(key_value_head_count, depth, token_count, segment_count, sizeof(nk_e4m3_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_haswell(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_haswell(nk_size_t key_value_head_count, nk_size_t depth,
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
    if (depth > nk_attention_max_depth_haswell_k)
        nk_attention_pack_e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_haswell_k);
    else
        nk_attention_pack_e4m3_haswell_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                        tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_e4m3_t const *keys, nk_size_t key_stride,
                                                         nk_e4m3_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_haswell_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_haswell_k)
        nk_attention_append_e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_e4m3_haswell_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_haswell(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_haswell_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_haswell_k)
        nk_attention_packed_e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
    else
        nk_attention_packed_e4m3_haswell_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_I8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // K in drain-free tiles and V token-major both pad positions to the 8-tile
    bytes = depth > nk_attention_max_depth_haswell_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth)
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 8,
                                           nk_size_round_up_to_multiple_(depth, 8));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_haswell(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                     nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                     nk_i8_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_haswell_k) {
        nk_attention_pack_i8_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                     key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                     nk_cap_haswell_k);
    }
    else {
        nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
        nk_size_t const depth_pairs = depth_padded / 2;
        nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                     segment_count, tasks_begin, 8, depth_padded, nk_cap_haswell_k);
        char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                             nk_attention_pack_directory_size_(segment_count);

        nk_size_t const total_tasks = segment_count * key_value_head_count;
        if (tasks_begin >= total_tasks) return nk_success_k;
        if (tasks_end > total_tasks) tasks_end = total_tasks;

        nk_size_t payload_segment = 0;
        nk_u64_t payload_offset = 0;
        for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
            nk_size_t const segment_idx = task_idx / key_value_head_count,
                            key_value_head_idx = task_idx % key_value_head_count;
            for (; payload_segment < segment_idx; payload_segment++)
                payload_offset += nk_attention_pack_segment_bytes_serial_(
                    nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 8,
                    depth_padded);
            nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
            nk_size_t const position_first = key_offsets[segment_idx];
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
                nk_attention_pack_slot_serial_(key_offsets, segment_idx), 8);
            nk_size_t const plane_bytes = position_count_padded * depth_padded;
            char *keys_plane = payload_base + payload_offset + key_value_head_idx * plane_bytes;
            char *values_plane = keys_plane + key_value_head_count * plane_bytes;

            // Eight zero-padded rows land in an aligned stage for each tile's register transpose.
            nk_align_(64) nk_i8_t stage[8 * nk_attention_max_depth_haswell_k];
            for (nk_size_t tile_idx = 0; tile_idx * 8 < position_count_padded; tile_idx++) {
                for (nk_size_t lane_idx = 0; lane_idx < 8; lane_idx++) {
                    nk_size_t const position_idx = tile_idx * 8 + lane_idx;
                    nk_attention_copy_row_b8_haswell_(
                        (char const *)keys + (position_first + position_idx) * key_stride + key_value_head_idx * depth,
                        stage + lane_idx * depth_padded, position_idx < position_count ? depth : 0, depth_padded);
                }
                char *keys_tile = keys_plane + tile_idx * depth_pairs * 16;
                for (nk_size_t pair_block = 0; pair_block < depth_pairs; pair_block += 8) {
                    __m128i rows_i16x8[8], columns_i16x8[8];
                    for (nk_size_t lane_idx = 0; lane_idx < 8; lane_idx++)
                        rows_i16x8[lane_idx] = _mm_loadu_si128(
                            (__m128i const *)(stage + lane_idx * depth_padded + pair_block * 2));
                    nk_attention_transpose_i16x8x8_haswell_(rows_i16x8, columns_i16x8);
                    for (nk_size_t pair_idx = 0; pair_idx < 8 && pair_block + pair_idx < depth_pairs; pair_idx++)
                        _mm_storeu_si128((__m128i *)(keys_tile + (pair_block + pair_idx) * 16),
                                         columns_i16x8[pair_idx]);
                }
            }

            // Pad the whole eight-position V tile so scalar broadcasts read initialized rows.
            for (nk_size_t position_idx = 0; position_idx < position_count_padded; position_idx++)
                nk_attention_copy_row_b8_haswell_(
                    (char const *)values + (position_first + position_idx) * value_stride + key_value_head_idx * depth,
                    values_plane + position_idx * depth_padded, position_idx < position_count ? depth : 0,
                    depth_padded);
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_i8_haswell(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                       nk_size_t value_stride, void *key_value_packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_haswell_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_haswell_k)
        nk_attention_append_i8_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    else
        nk_attention_append_i8_haswell_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                        tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_haswell(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_haswell(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_haswell_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_haswell_k)
        nk_attention_packed_i8_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                       depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                       tasks_end);
    else
        nk_attention_packed_i8_haswell_(queries, key_value_packed, output, log_sum_exp, head_count,
                                        key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                        band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_f32_haswell(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                      nk_f32_t *y, nk_size_t rows, nk_size_t head_count,
                                                      nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *cos_row = cos + r * half_depth;
        nk_f32_t const *sin_row = sin + r * half_depth;
        nk_f32_t const *x_row = (nk_f32_t const *)nk_advance_bytes_const_(x, r * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)nk_advance_bytes_(y, r * y_stride);
        for (nk_size_t h = 0; h != head_count; ++h) {
            nk_f32_t const *x_base = x_row + h * depth;
            nk_f32_t *y_base = y_row + h * depth;
            nk_size_t i = 0;
            for (; i + 8 <= half_depth; i += 8) {
                __m256 low_f32x8 = _mm256_loadu_ps(x_base + i);
                __m256 high_f32x8 = _mm256_loadu_ps(x_base + i + half_depth);
                __m256 cos_f32x8 = _mm256_loadu_ps(cos_row + i), sin_f32x8 = _mm256_loadu_ps(sin_row + i);
                _mm256_storeu_ps(y_base + i,
                                 _mm256_fmsub_ps(low_f32x8, cos_f32x8, _mm256_mul_ps(high_f32x8, sin_f32x8)));
                _mm256_storeu_ps(y_base + i + half_depth,
                                 _mm256_fmadd_ps(low_f32x8, sin_f32x8, _mm256_mul_ps(high_f32x8, cos_f32x8)));
            }
            for (; i != half_depth; ++i) {
                nk_f32_t low = x_base[i], high = x_base[i + half_depth];
                nk_f32_t cosine = cos_row[i], sine = sin_row[i];
                y_base[i] = low * cosine - high * sine;
                y_base[i + half_depth] = low * sine + high * cosine;
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_bf16_haswell(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                       nk_bf16_t *y, nk_size_t rows, nk_size_t head_count,
                                                       nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *cos_row = cos + r * half_depth;
        nk_f32_t const *sin_row = sin + r * half_depth;
        nk_bf16_t const *x_row = (nk_bf16_t const *)nk_advance_bytes_const_(x, r * x_stride);
        nk_bf16_t *y_row = (nk_bf16_t *)nk_advance_bytes_(y, r * y_stride);
        for (nk_size_t h = 0; h != head_count; ++h) {
            nk_bf16_t const *x_base = x_row + h * depth;
            nk_bf16_t *y_base = y_row + h * depth;
            nk_size_t i = 0;
            for (; i + 8 <= half_depth; i += 8) {
                nk_b256_vec_t low_vec, high_vec;
                nk_load_bf16x8_to_f32x8_haswell_(x_base + i, &low_vec);
                nk_load_bf16x8_to_f32x8_haswell_(x_base + i + half_depth, &high_vec);
                __m256 low_f32x8 = low_vec.ymm_ps, high_f32x8 = high_vec.ymm_ps;
                __m256 cos_f32x8 = _mm256_loadu_ps(cos_row + i), sin_f32x8 = _mm256_loadu_ps(sin_row + i);
                _mm_storeu_si128((__m128i *)(y_base + i),
                                 nk_f32x8_to_bf16x8_haswell_(
                                     _mm256_fmsub_ps(low_f32x8, cos_f32x8, _mm256_mul_ps(high_f32x8, sin_f32x8))));
                _mm_storeu_si128((__m128i *)(y_base + i + half_depth),
                                 nk_f32x8_to_bf16x8_haswell_(
                                     _mm256_fmadd_ps(low_f32x8, sin_f32x8, _mm256_mul_ps(high_f32x8, cos_f32x8))));
            }
            for (; i != half_depth; ++i) {
                nk_f32_t low, high;
                nk_bf16_to_f32_serial_(x_base + i, &low);
                nk_bf16_to_f32_serial_(x_base + i + half_depth, &high);
                nk_f32_t cosine = cos_row[i], sine = sin_row[i], rotated_low = low * cosine - high * sine,
                         rotated_high = low * sine + high * cosine;
                nk_f32_to_bf16_serial_(&rotated_low, y_base + i);
                nk_f32_to_bf16_serial_(&rotated_high, y_base + i + half_depth);
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_e4m3_haswell(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
                                                       nk_e4m3_t *y, nk_size_t rows, nk_size_t head_count,
                                                       nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,
                                                       nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_(depth % 2 == 0);
    nk_size_t const half_depth = depth / 2;
    for (nk_size_t r = 0; r != rows; ++r) {
        nk_f32_t const *cos_row = cos + r * half_depth;
        nk_f32_t const *sin_row = sin + r * half_depth;
        nk_e4m3_t const *x_row = (nk_e4m3_t const *)nk_advance_bytes_const_(x, r * x_stride);
        nk_e4m3_t *y_row = (nk_e4m3_t *)nk_advance_bytes_(y, r * y_stride);
        for (nk_size_t h = 0; h != head_count; ++h) {
            nk_e4m3_t const *x_base = x_row + h * depth;
            nk_e4m3_t *y_base = y_row + h * depth;
            nk_size_t i = 0;
            for (; i + 8 <= half_depth; i += 8) {
                nk_b256_vec_t low_vec, high_vec;
                nk_load_e4m3x8_to_f32x8_haswell_(x_base + i, &low_vec);
                nk_load_e4m3x8_to_f32x8_haswell_(x_base + i + half_depth, &high_vec);
                __m256 low_f32x8 = low_vec.ymm_ps, high_f32x8 = high_vec.ymm_ps;
                __m256 cos_f32x8 = _mm256_loadu_ps(cos_row + i), sin_f32x8 = _mm256_loadu_ps(sin_row + i);
                _mm_storel_epi64((__m128i *)(y_base + i),
                                 nk_f32x8_to_e4m3x8_haswell_(
                                     _mm256_fmsub_ps(low_f32x8, cos_f32x8, _mm256_mul_ps(high_f32x8, sin_f32x8))));
                _mm_storel_epi64((__m128i *)(y_base + i + half_depth),
                                 nk_f32x8_to_e4m3x8_haswell_(
                                     _mm256_fmadd_ps(low_f32x8, sin_f32x8, _mm256_mul_ps(high_f32x8, cos_f32x8))));
            }
            for (; i != half_depth; ++i) {
                nk_f32_t low, high;
                nk_e4m3_to_f32_serial_(x_base + i, &low);
                nk_e4m3_to_f32_serial_(x_base + i + half_depth, &high);
                nk_f32_t cosine = cos_row[i], sine = sin_row[i], rotated_low = low * cosine - high * sine,
                         rotated_high = low * sine + high * cosine;
                nk_f32_to_e4m3_serial_(&rotated_low, y_base + i);
                nk_f32_to_e4m3_serial_(&rotated_high, y_base + i + half_depth);
            }
        }
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_ATTENTION_HASWELL_H
