/**
 *  @file include/numkong/attention/skylake.h
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Ragged attention for AVX-512 Skylake-X generation CPUs.
 *
 *  @sa c/numkong/attention.h
 *
 *  Compatibility backend for AVX-512F machines without BF16 or AMX ISA extensions. Storage follows
 *  the <tt>dots/skylake.h</tt> conventions exactly: BF16 inputs stay BF16 at rest and widen to F32 inside
 *  the compute loops, shift-based, two ops per 16 lanes; E4M3 converts once to F16 during packing,
 *  so the in-loop widening is a single hardware @c VCVTPH2PS — the same asymmetry the GEMM family
 *  chose, trading one cheap pack-time pass for halved KV streaming traffic against F32 planes.
 *
 *  The panel structure matches the family design — per query row, KV is swept in panels with an
 *  exact online correction, a base-2 streaming softmax sharing the family's degree-7 polynomial,
 *  and a score core with four KV rows in flight on the dual FMA ports. Packed payload per segment:
 *  K planes then V planes, <tt>[key_value_head][position][channel]</tt> in 16-bit scalars with channels
 *  zero-padded to a multiple of 16, each plane spanning the segment's slot with zero rows past its
 *  keys, which appends fill in place. Heads deeper than 256 channels widen the query and accumulate
 *  scores in 256-channel chunks; the output accumulates in place.
 */
#ifndef NUMKONG_ATTENTION_SKYLAKE_H
#define NUMKONG_ATTENTION_SKYLAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SKYLAKE_

#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`
#include "numkong/cast/skylake.h"     // `nk_f32x16_to_bf16x16_skylake_`
#include "numkong/each/skylake.h"     // `nk_exp2_f32x16_skylake_`
#include "numkong/reduce/skylake.h"   // `nk_reduce_add_f32x16_skylake_`, `nk_reduce_max_f32x16_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,f16c,fma,bmi,bmi2"))), \
                             apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "f16c", "fma", "bmi", "bmi2")
#endif

enum {

    /** KV panel width in positions; the F32 score row (2 KB) stays L1-resident. */
    nk_attention_panel_skylake_k = 512,

    /** Channels of the query row widened at once; deeper heads accumulate scores across chunks. */
    nk_attention_depth_chunk_skylake_k = 256,

    /** Query rows of a backward block, two registers of F32 lanes in every Sᵀ and dPᵀ tile. */
    nk_attention_backward_rows_skylake_k = 32,

    /** Keys of a backward register tile, the four KV rows in flight of the forward score core. */
    nk_attention_backward_keys_skylake_k = 4,
};

/** One panel of the streaming base-2 softmax: merges the panel maximum into the running
 *  one, exponentiates the scores in place into weights, and folds the panel weight-sum
 *  into the running sum. Returns the correction 2^(m_old − m_new) the caller applies to
 *  its output accumulators. */
NUMKONG_INLINE nk_f32_t nk_attention_softmax_panel_skylake_(nk_f32_t *scores, nk_size_t panel_length, nk_f32_t scale2,
                                                            nk_f32_t *running_max2, nk_f32_t *running_sum) {
    __m512 max_f32x16 = _mm512_set1_ps(NUMKONG_F32_MIN);
    nk_size_t position_index = 0;
    for (; position_index + 16 <= panel_length; position_index += 16)
        max_f32x16 = _mm512_max_ps(max_f32x16, _mm512_loadu_ps(scores + position_index));
    if (position_index < panel_length) {
        __mmask16 const tail_m16 = (__mmask16)((1u << (panel_length - position_index)) - 1);
        max_f32x16 = _mm512_mask_max_ps(max_f32x16, tail_m16, max_f32x16,
                                        _mm512_maskz_loadu_ps(tail_m16, scores + position_index));
    }
    nk_f32_t const panel_max2 = nk_reduce_max_f32x16_skylake_(max_f32x16) * scale2;
    nk_f32_t const new_max2 = *running_max2 > panel_max2 ? *running_max2 : panel_max2;
    nk_f32_t const correction = _mm512_cvtss_f32(nk_exp2_f32x16_skylake_(_mm512_set1_ps(*running_max2 - new_max2)));
    *running_max2 = new_max2;

    __m512 const scale2_f32x16 = _mm512_set1_ps(scale2);
    __m512 const max2_f32x16 = _mm512_set1_ps(new_max2);
    __m512 sum_f32x16 = _mm512_setzero_ps();
    nk_size_t const panel_full = panel_length & ~(nk_size_t)15;
    __mmask16 const panel_tail_m16 = (__mmask16)((1u << (panel_length - panel_full)) - 1);
    for (position_index = 0; position_index < panel_full; position_index += 16) {
        __m512 weights_f32x16 = nk_exp2_f32x16_skylake_(
            _mm512_fmsub_ps(_mm512_loadu_ps(scores + position_index), scale2_f32x16, max2_f32x16));
        sum_f32x16 = _mm512_add_ps(sum_f32x16, weights_f32x16);
        _mm512_storeu_ps(scores + position_index, weights_f32x16);
    }
    if (position_index < panel_length) {
        __m512 weights_f32x16 = _mm512_maskz_mov_ps(
            panel_tail_m16, nk_exp2_f32x16_skylake_(
                                _mm512_fmsub_ps(_mm512_loadu_ps(scores + position_index), scale2_f32x16, max2_f32x16)));
        sum_f32x16 = _mm512_add_ps(sum_f32x16, weights_f32x16);
        _mm512_storeu_ps(scores + position_index, weights_f32x16);
    }
    *running_sum = *running_sum * correction + nk_reduce_add_f32x16_skylake_(sum_f32x16);
    return correction;
}

/** Widens 16 packed-plane BF16 scalars to F32 inside the hot loops. */
NUMKONG_INLINE __m512 nk_attention_load_bf16x16_skylake_(void const *plane_chunk) {
    nk_b512_vec_t widened;
    nk_load_bf16x16_to_f32x16_skylake_(plane_chunk, &widened);
    return widened.zmm_ps;
}

/** Widens 16 packed-plane F16 scalars, the E4M3 planes at rest, to F32 inside the hot loops. */
NUMKONG_INLINE __m512 nk_attention_load_f16x16_skylake_(void const *plane_chunk) {
    nk_b512_vec_t widened;
    nk_load_f16x16_to_f32x16_skylake_(plane_chunk, &widened);
    return widened.zmm_ps;
}

/** Narrows @p count contiguous BF16 elements into plane scalars, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_narrow_bf16_skylake_(void const *source, void *destination, nk_size_t count,
                                                      nk_size_t padded) {
    nk_b256_vec_t chunk_vec; // BF16 stays BF16 at rest, like the dots family
    for (nk_size_t channel_index = 0; channel_index < padded; channel_index += 16) {
        nk_size_t const chunk = channel_index < count ? (count - channel_index < 16 ? count - channel_index : 16) : 0;
        nk_partial_load_b16x16_skylake_((nk_bf16_t const *)source + channel_index, &chunk_vec, chunk);
        _mm256_storeu_si256((__m256i *)((nk_bf16_t *)destination + channel_index), chunk_vec.ymm);
    }
}

/** Narrows @p count contiguous E4M3 elements into F16 plane scalars, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_narrow_e4m3_skylake_(void const *source, void *destination, nk_size_t count,
                                                      nk_size_t padded) {
    nk_b256_vec_t converted_vec; // E4M3 converts once to F16, so the hot loops widen with one VCVTPH2PS
    for (nk_size_t channel_index = 0; channel_index < padded; channel_index += 16) {
        nk_size_t const chunk = channel_index < count ? (count - channel_index < 16 ? count - channel_index : 16) : 0;
        nk_partial_load_e4m3x16_to_f16x16_skylake_((char const *)source + channel_index, &converted_vec, chunk);
        _mm256_storeu_si256((__m256i *)((nk_f16_t *)destination + channel_index), converted_vec.ymm);
    }
}

/** Widens @p count raw BF16 query elements to F32 in @p destination, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_widen_bf16_skylake_(void const *source, nk_f32_t *destination, nk_size_t count,
                                                     nk_size_t padded) {
    nk_size_t channel_index = 0;
    nk_b512_vec_t widened;
    for (; channel_index + 16 <= count; channel_index += 16) {
        nk_load_bf16x16_to_f32x16_skylake_((nk_bf16_t const *)source + channel_index, &widened);
        _mm512_storeu_ps(destination + channel_index, widened.zmm_ps);
    }
    if (channel_index < count) {
        nk_partial_load_bf16x16_to_f32x16_skylake_((nk_bf16_t const *)source + channel_index, &widened,
                                                   count - channel_index);
        _mm512_storeu_ps(destination + channel_index, widened.zmm_ps);
        channel_index += 16;
    }
    for (; channel_index < padded; channel_index += 16)
        _mm512_storeu_ps(destination + channel_index, _mm512_setzero_ps());
}

/** Widens @p count raw E4M3 query elements to F32 in @p destination, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_widen_e4m3_skylake_(void const *source, nk_f32_t *destination, nk_size_t count,
                                                     nk_size_t padded) {
    nk_size_t channel_index = 0;
    nk_b512_vec_t widened;
    for (; channel_index + 16 <= count; channel_index += 16) {
        nk_load_e4m3x16_to_f32x16_skylake_((nk_e4m3_t const *)source + channel_index, &widened);
        _mm512_storeu_ps(destination + channel_index, widened.zmm_ps);
    }
    if (channel_index < count) {
        nk_partial_load_e4m3x16_to_f32x16_skylake_((nk_e4m3_t const *)source + channel_index, &widened,
                                                   count - channel_index);
        _mm512_storeu_ps(destination + channel_index, widened.zmm_ps);
        channel_index += 16;
    }
    for (; channel_index < padded; channel_index += 16)
        _mm512_storeu_ps(destination + channel_index, _mm512_setzero_ps());
}

/** Bytes of a pack whose planes hold 16-bit scalars for both dtypes, BF16 or F16. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_skylake_(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count) {
    nk_size_t const unit_bytes = nk_size_round_up_to_multiple_(depth, 16) * sizeof(nk_bf16_t);
    return nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, unit_bytes);
}

NUMKONG_INLINE void nk_attention_pack_bf16_skylake_(                                   //
    nk_bf16_t const *keys, nk_bf16_t const *values,                                    //
    nk_size_t key_value_head_count, nk_size_t depth,                                   //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed,              //
    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, depth_padded * sizeof(nk_bf16_t), nk_cap_skylake_k);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        for (; payload_segment < segment_index; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                depth_padded * sizeof(nk_bf16_t));
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_index);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const position_first = key_offsets[segment_index];
        nk_size_t const plane_bytes = slot_positions * depth_padded * sizeof(nk_bf16_t);
        char *keys_plane = payload_base + payload_offset + key_value_head_index * plane_bytes;
        char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions,
                                            depth_padded * sizeof(nk_bf16_t));
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions,
                                            depth_padded * sizeof(nk_bf16_t));
        for (nk_size_t position_index = 0; position_index < position_count; position_index++) {
            nk_attention_narrow_bf16_skylake_((char const *)keys + (position_first + position_index) * key_stride +
                                                  key_value_head_index * depth * sizeof(nk_bf16_t),
                                              keys_plane + position_index * depth_padded * sizeof(nk_bf16_t), depth,
                                              depth_padded);
            nk_attention_narrow_bf16_skylake_((char const *)values + (position_first + position_index) * value_stride +
                                                  key_value_head_index * depth * sizeof(nk_bf16_t),
                                              values_plane + position_index * depth_padded * sizeof(nk_bf16_t), depth,
                                              depth_padded);
        }
    }
}

NUMKONG_INLINE void nk_attention_pack_e4m3_skylake_(                                   //
    nk_e4m3_t const *keys, nk_e4m3_t const *values,                                    //
    nk_size_t key_value_head_count, nk_size_t depth,                                   //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed,              //
    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, depth_padded * sizeof(nk_bf16_t), nk_cap_skylake_k);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        for (; payload_segment < segment_index; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                depth_padded * sizeof(nk_bf16_t));
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_index);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const position_first = key_offsets[segment_index];
        nk_size_t const plane_bytes = slot_positions * depth_padded * sizeof(nk_bf16_t);
        char *keys_plane = payload_base + payload_offset + key_value_head_index * plane_bytes;
        char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions,
                                            depth_padded * sizeof(nk_bf16_t));
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions,
                                            depth_padded * sizeof(nk_bf16_t));
        for (nk_size_t position_index = 0; position_index < position_count; position_index++) {
            nk_attention_narrow_e4m3_skylake_((char const *)keys + (position_first + position_index) * key_stride +
                                                  key_value_head_index * depth * sizeof(nk_e4m3_t),
                                              keys_plane + position_index * depth_padded * sizeof(nk_bf16_t), depth,
                                              depth_padded);
            nk_attention_narrow_e4m3_skylake_((char const *)values + (position_first + position_index) * value_stride +
                                                  key_value_head_index * depth * sizeof(nk_e4m3_t),
                                              values_plane + position_index * depth_padded * sizeof(nk_bf16_t), depth,
                                              depth_padded);
        }
    }
}

/** Appends rows after each segment's keys in a Skylake BF16 pack, using its own row writer. */
NUMKONG_INLINE void nk_attention_append_bf16_skylake_(nk_bf16_t const *keys, nk_bf16_t const *values,
                                                      nk_u32_t const *append_counts, nk_size_t key_stride,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16),
                    row_bytes = depth_padded * sizeof(nk_bf16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_index, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_index = 0; row_index < task.rows; row_index++) {
            nk_size_t const source = task.first_row + row_index, position = task.length + row_index;
            nk_attention_narrow_bf16_skylake_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                (task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_narrow_bf16_skylake_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                (task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Widens keys @p key_begin up to @p key_end into F32 rows as wide as the pack's. */
NUMKONG_INLINE void nk_attention_unpack_bf16_skylake_(nk_byte_t const *keys_head, nk_byte_t const *values_head,
                                                      nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                      nk_f32_t *keys, nk_f32_t *values) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_bf16_t);
    for (nk_size_t position_index = key_begin; position_index < key_end; position_index++) {
        nk_size_t const first_value = (position_index - key_begin) * depth_padded;
        nk_attention_widen_bf16_skylake_(keys_head + position_index * row_bytes, keys + first_value, depth,
                                         depth_padded);
        nk_attention_widen_bf16_skylake_(values_head + position_index * row_bytes, values + first_value, depth,
                                         depth_padded);
    }
}

/** Appends rows after each segment's keys in a Skylake E4M3 pack, using its own row writer. */
NUMKONG_INLINE void nk_attention_append_e4m3_skylake_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                      nk_u32_t const *append_counts, nk_size_t key_stride,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16),
                    row_bytes = depth_padded * sizeof(nk_bf16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_index, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_index = 0; row_index < task.rows; row_index++) {
            nk_size_t const source = task.first_row + row_index, position = task.length + row_index;
            nk_attention_narrow_e4m3_skylake_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_e4m3_t),
                (task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_narrow_e4m3_skylake_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_e4m3_t),
                (task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Mask of the output channels in the 16-wide chunk at @p channel_index, short on the last one. */
NUMKONG_INLINE __mmask16 nk_attention_channel_mask_skylake_(nk_size_t channel_index, nk_size_t depth) {
    return channel_index + 16 <= depth ? (__mmask16)0xFFFF : (__mmask16)((1u << (depth - channel_index)) - 1);
}

NUMKONG_INLINE void nk_attention_zero_row_skylake_(nk_f32_t *output_row, nk_size_t depth) {
    for (nk_size_t channel_index = 0; channel_index < depth; channel_index += 16)
        _mm512_mask_storeu_ps(output_row + channel_index, nk_attention_channel_mask_skylake_(channel_index, depth),
                              _mm512_setzero_ps());
}

NUMKONG_INLINE void nk_attention_scale_row_skylake_(nk_f32_t *output_row, nk_size_t depth, nk_f32_t factor) {
    __m512 const factor_f32x16 = _mm512_set1_ps(factor);
    for (nk_size_t channel_index = 0; channel_index < depth; channel_index += 16) {
        __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel_index, depth);
        _mm512_mask_storeu_ps(
            output_row + channel_index, channel_m16,
            _mm512_mul_ps(_mm512_maskz_loadu_ps(channel_m16, output_row + channel_index), factor_f32x16));
    }
}

/** Scores of one panel of BF16 keys against the query, four KV rows in flight, widening in-loop. */
NUMKONG_INLINE void nk_attention_scores_panel_bf16_skylake_(                                //
    char const *query_source, nk_f32_t *query_row, nk_f32_t *scores, char const *keys_rows, //
    nk_size_t panel_length, nk_size_t depth, nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    nk_size_t position_index = 0;
    for (; position_index < panel_length; position_index += 16)
        _mm512_store_ps(scores + position_index, _mm512_setzero_ps());
    for (nk_size_t chunk_start = 0; chunk_start < depth_padded; chunk_start += nk_attention_depth_chunk_skylake_k) {
        nk_size_t const chunk_padded = depth_padded - chunk_start < nk_attention_depth_chunk_skylake_k
                                           ? depth_padded - chunk_start
                                           : nk_attention_depth_chunk_skylake_k;
        nk_attention_widen_bf16_skylake_(query_source + chunk_start * sizeof(nk_bf16_t), query_row,
                                         depth - chunk_start < chunk_padded ? depth - chunk_start : chunk_padded,
                                         chunk_padded);
        for (position_index = 0; position_index < panel_length; position_index += 4) {
            // Rows past the panel repeat the last live one; scores go unread.
            nk_size_t const live_last = panel_length - position_index - 1;
            char const *keys_row0 = keys_rows + position_index * plane_row_bytes + chunk_start * sizeof(nk_bf16_t);
            char const *keys_row1 = keys_row0 + (live_last < 1 ? live_last : 1) * plane_row_bytes;
            char const *keys_row2 = keys_row0 + (live_last < 2 ? live_last : 2) * plane_row_bytes;
            char const *keys_row3 = keys_row0 + (live_last < 3 ? live_last : 3) * plane_row_bytes;
            __m512 accumulator0_f32x16 = _mm512_setzero_ps(), accumulator1_f32x16 = _mm512_setzero_ps();
            __m512 accumulator2_f32x16 = _mm512_setzero_ps(), accumulator3_f32x16 = _mm512_setzero_ps();
            for (nk_size_t channel_index = 0; channel_index < chunk_padded; channel_index += 16) {
                __m512 const query_f32x16 = _mm512_load_ps(query_row + channel_index);
                nk_size_t const chunk_bytes = channel_index * sizeof(nk_bf16_t);
                accumulator0_f32x16 = _mm512_fmadd_ps(
                    query_f32x16, nk_attention_load_bf16x16_skylake_(keys_row0 + chunk_bytes), accumulator0_f32x16);
                accumulator1_f32x16 = _mm512_fmadd_ps(
                    query_f32x16, nk_attention_load_bf16x16_skylake_(keys_row1 + chunk_bytes), accumulator1_f32x16);
                accumulator2_f32x16 = _mm512_fmadd_ps(
                    query_f32x16, nk_attention_load_bf16x16_skylake_(keys_row2 + chunk_bytes), accumulator2_f32x16);
                accumulator3_f32x16 = _mm512_fmadd_ps(
                    query_f32x16, nk_attention_load_bf16x16_skylake_(keys_row3 + chunk_bytes), accumulator3_f32x16);
            }
            scores[position_index + 0] += nk_reduce_add_f32x16_skylake_(accumulator0_f32x16);
            scores[position_index + 1] += nk_reduce_add_f32x16_skylake_(accumulator1_f32x16);
            scores[position_index + 2] += nk_reduce_add_f32x16_skylake_(accumulator2_f32x16);
            scores[position_index + 3] += nk_reduce_add_f32x16_skylake_(accumulator3_f32x16);
        }
    }
}

/** Scores one panel of E4M3 keys held as F16 planes against the query; the BF16 twin otherwise. */
NUMKONG_INLINE void nk_attention_scores_panel_e4m3_skylake_(                                //
    char const *query_source, nk_f32_t *query_row, nk_f32_t *scores, char const *keys_rows, //
    nk_size_t panel_length, nk_size_t depth, nk_size_t depth_padded, nk_size_t plane_row_bytes) {
    nk_size_t position_index = 0;
    for (; position_index < panel_length; position_index += 16)
        _mm512_store_ps(scores + position_index, _mm512_setzero_ps());
    for (nk_size_t chunk_start = 0; chunk_start < depth_padded; chunk_start += nk_attention_depth_chunk_skylake_k) {
        nk_size_t const chunk_padded = depth_padded - chunk_start < nk_attention_depth_chunk_skylake_k
                                           ? depth_padded - chunk_start
                                           : nk_attention_depth_chunk_skylake_k;
        nk_attention_widen_e4m3_skylake_(query_source + chunk_start * sizeof(nk_e4m3_t), query_row,
                                         depth - chunk_start < chunk_padded ? depth - chunk_start : chunk_padded,
                                         chunk_padded);
        for (position_index = 0; position_index < panel_length; position_index += 4) {
            // Rows past the panel repeat the last live one; scores go unread.
            nk_size_t const live_last = panel_length - position_index - 1;
            char const *keys_row0 = keys_rows + position_index * plane_row_bytes + chunk_start * sizeof(nk_f16_t);
            char const *keys_row1 = keys_row0 + (live_last < 1 ? live_last : 1) * plane_row_bytes;
            char const *keys_row2 = keys_row0 + (live_last < 2 ? live_last : 2) * plane_row_bytes;
            char const *keys_row3 = keys_row0 + (live_last < 3 ? live_last : 3) * plane_row_bytes;
            __m512 accumulator0_f32x16 = _mm512_setzero_ps(), accumulator1_f32x16 = _mm512_setzero_ps();
            __m512 accumulator2_f32x16 = _mm512_setzero_ps(), accumulator3_f32x16 = _mm512_setzero_ps();
            for (nk_size_t channel_index = 0; channel_index < chunk_padded; channel_index += 16) {
                __m512 const query_f32x16 = _mm512_load_ps(query_row + channel_index);
                nk_size_t const chunk_bytes = channel_index * sizeof(nk_f16_t);
                accumulator0_f32x16 = _mm512_fmadd_ps(
                    query_f32x16, nk_attention_load_f16x16_skylake_(keys_row0 + chunk_bytes), accumulator0_f32x16);
                accumulator1_f32x16 = _mm512_fmadd_ps(
                    query_f32x16, nk_attention_load_f16x16_skylake_(keys_row1 + chunk_bytes), accumulator1_f32x16);
                accumulator2_f32x16 = _mm512_fmadd_ps(
                    query_f32x16, nk_attention_load_f16x16_skylake_(keys_row2 + chunk_bytes), accumulator2_f32x16);
                accumulator3_f32x16 = _mm512_fmadd_ps(
                    query_f32x16, nk_attention_load_f16x16_skylake_(keys_row3 + chunk_bytes), accumulator3_f32x16);
            }
            scores[position_index + 0] += nk_reduce_add_f32x16_skylake_(accumulator0_f32x16);
            scores[position_index + 1] += nk_reduce_add_f32x16_skylake_(accumulator1_f32x16);
            scores[position_index + 2] += nk_reduce_add_f32x16_skylake_(accumulator2_f32x16);
            scores[position_index + 3] += nk_reduce_add_f32x16_skylake_(accumulator3_f32x16);
        }
    }
}

/** Adds the panel's weights, each rounded once to BF16, times its BF16 value rows into
 *  @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_bf16_skylake_(nk_f32_t *output_row, nk_f32_t const *scores,
                                                            char const *values_rows, nk_size_t panel_length,
                                                            nk_size_t depth, nk_size_t plane_row_bytes) {
    for (nk_size_t position_index = 0; position_index < panel_length; position_index++) {
        __m512 const weight_f32x16 = nk_bf16x16_to_f32x16_skylake_(
            nk_f32x16_to_bf16x16_skylake_(_mm512_set1_ps(scores[position_index])));
        char const *values_row = values_rows + position_index * plane_row_bytes;
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index += 16) {
            __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel_index, depth);
            _mm512_mask_storeu_ps(
                output_row + channel_index, channel_m16,
                _mm512_fmadd_ps(weight_f32x16,
                                nk_attention_load_bf16x16_skylake_(values_row + channel_index * sizeof(nk_bf16_t)),
                                _mm512_maskz_loadu_ps(channel_m16, output_row + channel_index)));
        }
    }
}

/** Adds the panel's weights, each rounded once to F16, times its F16-held E4M3 value rows into
 *  @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_e4m3_skylake_(nk_f32_t *output_row, nk_f32_t const *scores,
                                                            char const *values_rows, nk_size_t panel_length,
                                                            nk_size_t depth, nk_size_t plane_row_bytes) {
    for (nk_size_t position_index = 0; position_index < panel_length; position_index++) {
        __m512 const weight_f32x16 = _mm512_cvtph_ps(
            _mm512_cvtps_ph(_mm512_set1_ps(scores[position_index]), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        char const *values_row = values_rows + position_index * plane_row_bytes;
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index += 16) {
            __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel_index, depth);
            _mm512_mask_storeu_ps(
                output_row + channel_index, channel_m16,
                _mm512_fmadd_ps(weight_f32x16,
                                nk_attention_load_f16x16_skylake_(values_row + channel_index * sizeof(nk_f16_t)),
                                _mm512_maskz_loadu_ps(channel_m16, output_row + channel_index)));
        }
    }
}

/** BF16 attention core: per query row, panel-flash with an exact online correction. */
NUMKONG_INLINE void nk_attention_packed_bf16_skylake_(                                               //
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
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_bf16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_skylake_k;

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_depth_chunk_skylake_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_skylake_k];

    for (nk_size_t head_index = 0; head_index < head_count && tasks_begin < tasks_end; head_index++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_index) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_index) / head_count;
        for (nk_size_t segment_index = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_index < segment_count && query_offsets[segment_index] < token_end; segment_index++) {
            nk_size_t const query_first = query_offsets[segment_index], query_end = query_offsets[segment_index + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_index];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * plane_row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_index] +
                                     (head_index / head_group_size) * plane_bytes;
            char const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_index = row_begin; row_index < row_end; row_index++) {
                char const *query_source = (char const *)queries + (query_first + row_index) * query_stride +
                                           head_index * depth * sizeof(nk_bf16_t);
                nk_size_t const token = query_first + row_index;
                nk_f32_t *output_row = output + token * output_stride_floats + head_index * depth;
                nk_attention_zero_row_skylake_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_bf16_skylake_(query_source, query_row, scores,
                                                            keys_plane + panel_start * plane_row_bytes, panel_length,
                                                            depth, depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_skylake_(scores, panel_length, scale2,
                                                                                    &running_max2, &running_sum);
                    nk_attention_scale_row_skylake_(output_row, depth, correction);
                    nk_attention_weighted_sum_bf16_skylake_(output_row, scores,
                                                            values_plane + panel_start * plane_row_bytes, panel_length,
                                                            depth, plane_row_bytes);
                }

                nk_attention_scale_row_skylake_(output_row, depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_index] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                    running_sum);
            }
        }
    }
}

/** Transposes 16 rows of 16 32-bit lanes in place, bit patterns unchanged. */
NUMKONG_INLINE void nk_attention_transpose_b32x16x16_skylake_(__m512i rows_b32x16[16]) {
    __m512i pairs_b32x16[16], quads_b32x16[16];
    for (nk_size_t row = 0; row < 16; row += 2) {
        pairs_b32x16[row] = _mm512_unpacklo_epi32(rows_b32x16[row], rows_b32x16[row + 1]);
        pairs_b32x16[row + 1] = _mm512_unpackhi_epi32(rows_b32x16[row], rows_b32x16[row + 1]);
    }
    for (nk_size_t row = 0; row < 16; row += 4) {
        quads_b32x16[row] = _mm512_unpacklo_epi64(pairs_b32x16[row], pairs_b32x16[row + 2]);
        quads_b32x16[row + 1] = _mm512_unpackhi_epi64(pairs_b32x16[row], pairs_b32x16[row + 2]);
        quads_b32x16[row + 2] = _mm512_unpacklo_epi64(pairs_b32x16[row + 1], pairs_b32x16[row + 3]);
        quads_b32x16[row + 3] = _mm512_unpackhi_epi64(pairs_b32x16[row + 1], pairs_b32x16[row + 3]);
    }
    // Quad j holds column 4L + j of four rows in 128-bit lane L; gather each lane across the quads
    for (nk_size_t column = 0; column < 4; column++) {
        __m512i const even_low_b32x16 = _mm512_shuffle_i32x4(quads_b32x16[column], quads_b32x16[4 + column], 0x88);
        __m512i const odd_low_b32x16 = _mm512_shuffle_i32x4(quads_b32x16[column], quads_b32x16[4 + column], 0xDD);
        __m512i const even_high_b32x16 = _mm512_shuffle_i32x4(quads_b32x16[8 + column], quads_b32x16[12 + column],
                                                              0x88);
        __m512i const odd_high_b32x16 = _mm512_shuffle_i32x4(quads_b32x16[8 + column], quads_b32x16[12 + column], 0xDD);
        rows_b32x16[column] = _mm512_shuffle_i32x4(even_low_b32x16, even_high_b32x16, 0x88);
        rows_b32x16[4 + column] = _mm512_shuffle_i32x4(odd_low_b32x16, odd_high_b32x16, 0x88);
        rows_b32x16[8 + column] = _mm512_shuffle_i32x4(even_low_b32x16, even_high_b32x16, 0xDD);
        rows_b32x16[12 + column] = _mm512_shuffle_i32x4(odd_low_b32x16, odd_high_b32x16, 0xDD);
    }
}

/** SIMD twin of @c nk_attention_backward_begin_serial_: zeroes the gradient rows of
 *  task @p task_index. */
NUMKONG_INLINE void nk_attention_backward_zero_skylake_(void const *key_value_packed, nk_f32_t *query_gradient,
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
        nk_attention_zero_row_skylake_(key_gradient + first_gradient + position_index * gradient_stride_floats, depth);
        nk_attention_zero_row_skylake_(value_gradient + first_gradient + position_index * gradient_stride_floats,
                                       depth);
    }
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    for (nk_size_t token = query_offsets[segment_index]; token < query_offsets[segment_index + 1]; token++)
        nk_attention_zero_row_skylake_(
            query_gradient + token * query_gradient_stride_floats + key_value_head_index * head_group_size * depth,
            head_group_size * depth);
}

/** F32 scratch values of one backward block at @p depth channels padded to 16: Qᵀ, dOᵀ, Q and dO
 *  rows, one key tile's weights, a whole panel's score gradients, and four values per row. */
NUMKONG_INLINE nk_size_t nk_attention_backward_scratch_f32_skylake_(nk_size_t depth) {
    return (4 * nk_size_round_up_to_multiple_(depth, 16) + nk_attention_backward_keys_skylake_k +
            nk_attention_panel_skylake_k + 4) *
           nk_attention_backward_rows_skylake_k;
}

/** A panel of F32 key and value rows and the block scratch, at every depth. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_bf16_skylake_(nk_size_t depth) {
    return (2 * nk_attention_panel_skylake_k * nk_size_round_up_to_multiple_(depth, 16) +
            nk_attention_backward_scratch_f32_skylake_(depth)) *
           sizeof(nk_f32_t);
}

/** Whether all @p count floats are finite; NaN and infinity alike fail. */
NUMKONG_INLINE int nk_attention_backward_finite_f32_skylake_(nk_f32_t const *values, nk_size_t count) {
    __mmask16 special_m16 = 0;
    for (nk_size_t index = 0; index < count; index += 16) {
        __mmask16 const live_m16 = nk_attention_channel_mask_skylake_(index, count);
        // Quiet NaN, both infinities and signaling NaN
        special_m16 |= _mm512_mask_fpclass_ps_mask(live_m16, _mm512_maskz_loadu_ps(live_m16, values + index), 0x99);
    }
    return special_m16 == 0;
}

/** dS of 16 rows against one key whose lanes in @p score_gradient_f32x16 are not finite: where dO,
 *  V and O are finite, dO · (V − O) again as mantissa products under their largest exponent, then
 *  P and the scale through the serial @c nk_attention_backward_recentered_serial_. F32 dO rows sit
 *  @p depth_padded apart, from the first at @p gradient_rows. */
NUMKONG_INLINE __m512 nk_attention_backward_recenter_f32x16_skylake_(__m512 score_gradient_f32x16, __m512 weight_f32x16,
                                                                     nk_f32_t const *gradient_rows,
                                                                     nk_size_t depth_padded, nk_f32_t const *value_row,
                                                                     nk_f32_t const *const *output_rows,
                                                                     nk_size_t depth, nk_f32_t scale) {
    // Quiet NaN, both infinities and signaling NaN
    if (!_mm512_fpclass_ps_mask(score_gradient_f32x16, 0x99)) return score_gradient_f32x16;
    __m512 const half_f32x16 = _mm512_set1_ps(0.5f);
    nk_f32_t gradients[16], weights[16];
    _mm512_storeu_ps(gradients, score_gradient_f32x16), _mm512_storeu_ps(weights, weight_f32x16);
    for (nk_size_t lane = 0; lane < 16; lane++) {
        if (!output_rows[lane] || nk_f32_is_finite_serial_(gradients[lane])) continue;
        nk_f32_t const *gradient_row = gradient_rows + lane * depth_padded;
        __mmask16 special_m16 = 0;
        __m512 largest_f32x16 = _mm512_set1_ps(-NUMKONG_F32_INF);
        for (nk_size_t channel = 0; channel < depth; channel += 16) {
            __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel, depth);
            __m512 const gradient_f32x16 = _mm512_loadu_ps(gradient_row + channel);
            __m512 const difference_f32x16 = _mm512_sub_ps(
                _mm512_mul_ps(_mm512_maskz_loadu_ps(channel_m16, value_row + channel), half_f32x16),
                _mm512_mul_ps(_mm512_maskz_loadu_ps(channel_m16, output_rows[lane] + channel), half_f32x16));
            special_m16 |= _mm512_fpclass_ps_mask(gradient_f32x16, 0x99) |
                           _mm512_fpclass_ps_mask(difference_f32x16, 0x99);
            // Zero lanes take −∞ exponents, so they never raise the largest
            largest_f32x16 = _mm512_max_ps(
                largest_f32x16, _mm512_add_ps(_mm512_getexp_ps(gradient_f32x16), _mm512_getexp_ps(difference_f32x16)));
        }
        if (special_m16) continue;
        nk_f32_t const largest = nk_reduce_max_f32x16_skylake_(largest_f32x16);
        // Terms sum under 2 to half the exponent range, so the small ones stay normal
        nk_i32_t const base = largest == -NUMKONG_F32_INF ? 0 : (nk_i32_t)largest + 1 - FLT_MAX_EXP / 2;
        __m512 const base_f32x16 = _mm512_set1_ps((nk_f32_t)(base - 1));
        __m512 centered_f32x16 = _mm512_setzero_ps(), compensation_f32x16 = _mm512_setzero_ps();
        for (nk_size_t channel = 0; channel < depth && largest != -NUMKONG_F32_INF; channel += 16) {
            __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel, depth);
            __m512 const gradient_f32x16 = _mm512_loadu_ps(gradient_row + channel);
            __m512 const difference_f32x16 = _mm512_sub_ps(
                _mm512_mul_ps(_mm512_maskz_loadu_ps(channel_m16, value_row + channel), half_f32x16),
                _mm512_mul_ps(_mm512_maskz_loadu_ps(channel_m16, output_rows[lane] + channel), half_f32x16));
            __m512 const exponent_f32x16 = _mm512_sub_ps(
                _mm512_add_ps(_mm512_getexp_ps(gradient_f32x16), _mm512_getexp_ps(difference_f32x16)), base_f32x16);
            __m512 const product_f32x16 = _mm512_mul_ps(
                _mm512_getmant_ps(gradient_f32x16, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src),
                _mm512_getmant_ps(difference_f32x16, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src));
            // Zero products under −∞ exponents scale to NaN, so they are masked out
            __mmask16 const nonzero_m16 = _mm512_cmp_ps_mask(product_f32x16, _mm512_setzero_ps(), _CMP_NEQ_OQ);
            __m512 const term_f32x16 = _mm512_maskz_mov_ps(nonzero_m16,
                                                           _mm512_scalef_ps(product_f32x16, exponent_f32x16));
            __m512 const running_f32x16 = _mm512_add_ps(centered_f32x16, term_f32x16);
            __m512 const recovered_f32x16 = _mm512_sub_ps(running_f32x16, centered_f32x16);
            compensation_f32x16 = _mm512_add_ps(
                compensation_f32x16,
                _mm512_add_ps(_mm512_sub_ps(centered_f32x16, _mm512_sub_ps(running_f32x16, recovered_f32x16)),
                              _mm512_sub_ps(term_f32x16, recovered_f32x16)));
            centered_f32x16 = running_f32x16;
        }
        nk_f32_t sums[16], compensations[16];
        _mm512_storeu_ps(sums, centered_f32x16), _mm512_storeu_ps(compensations, compensation_f32x16);
        gradients[lane] = nk_attention_backward_recentered_serial_(
            gradients[lane], nk_attention_backward_compensated_serial_(sums, compensations, 16), base, weights[lane],
            scale);
    }
    return _mm512_loadu_ps(gradients);
}

/** One key tile of a backward block: Sᵀ and dPᵀ for four keys against the block's 32 rows, their
 *  weights P and score gradients dS, then dV and dK of those keys over the rows. Keys past
 *  @p tile_live repeat the last live row; they are invisible to every row and never stored.
 *  Unless @p finite_rows, a row adds only to the keys it sees wherever some row misses a key.
 *  Each row's O at @p output_rows serves @c nk_attention_backward_recenter_f32x16_skylake_. */
NUMKONG_INLINE void nk_attention_backward_tile_f32x16x2_skylake_(
    nk_f32_t const *keys, nk_f32_t const *values, nk_size_t row_values, nk_size_t tile_first, nk_size_t tile_live,
    nk_size_t key_first, nk_size_t depth, nk_size_t live_rows, nk_f32_t const *queries_transposed,
    nk_f32_t const *gradients_transposed, nk_f32_t const *query_rows, nk_f32_t const *gradient_rows,
    nk_f32_t const *log_sum_exp2, nk_f32_t const *row_dots, nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
    nk_f32_t const *const *output_rows, nk_f32_t scale, nk_f32_t scale2, nk_f32_t *weights, nk_f32_t *score_gradients,
    nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows, nk_size_t gradient_stride_floats, int finite_rows) {
    nk_size_t const rows = nk_attention_backward_rows_skylake_k,
                    depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_f32_t const *key_rows[4], *value_rows[4];
    for (nk_size_t key = 0; key < 4; key++) {
        nk_size_t const offset = (tile_first - key_first + (key < tile_live ? key : tile_live - 1)) * row_values;
        key_rows[key] = keys + offset, value_rows[key] = values + offset;
    }
    __m512 scores_f32x16[4][2], products_f32x16[4][2];
    for (nk_size_t key = 0; key < 4; key++)
        for (nk_size_t half = 0; half < 2; half++)
            scores_f32x16[key][half] = _mm512_setzero_ps(), products_f32x16[key][half] = _mm512_setzero_ps();
    for (nk_size_t channel = 0; channel < depth; channel++) {
        __m512 const query0_f32x16 = _mm512_loadu_ps(queries_transposed + channel * rows);
        __m512 const query1_f32x16 = _mm512_loadu_ps(queries_transposed + channel * rows + 16);
        __m512 const gradient0_f32x16 = _mm512_loadu_ps(gradients_transposed + channel * rows);
        __m512 const gradient1_f32x16 = _mm512_loadu_ps(gradients_transposed + channel * rows + 16);
        for (nk_size_t key = 0; key < 4; key++) {
            __m512 const key_f32x16 = _mm512_set1_ps(key_rows[key][channel]);
            __m512 const value_f32x16 = _mm512_set1_ps(value_rows[key][channel]);
            scores_f32x16[key][0] = _mm512_fmadd_ps(key_f32x16, query0_f32x16, scores_f32x16[key][0]);
            scores_f32x16[key][1] = _mm512_fmadd_ps(key_f32x16, query1_f32x16, scores_f32x16[key][1]);
            products_f32x16[key][0] = _mm512_fmadd_ps(value_f32x16, gradient0_f32x16, products_f32x16[key][0]);
            products_f32x16[key][1] = _mm512_fmadd_ps(value_f32x16, gradient1_f32x16, products_f32x16[key][1]);
        }
    }
    __m512 const scale_f32x16 = _mm512_set1_ps(scale), scale2_f32x16 = _mm512_set1_ps(scale2);
    for (nk_size_t key = 0; key < 4; key++) {
        __m512i const position_i32x16 = _mm512_set1_epi32((int)(tile_first + key));
        for (nk_size_t half = 0; half < 2; half++) {
            __mmask16 const visible_m16 =
                _mm512_cmple_epi32_mask(_mm512_loadu_si512(visible_begin + half * 16), position_i32x16) &
                _mm512_cmplt_epi32_mask(position_i32x16, _mm512_loadu_si512(visible_end + half * 16));
            __m512 const weight_f32x16 = _mm512_maskz_mov_ps(
                visible_m16, nk_exp2_f32x16_skylake_(_mm512_fmsub_ps(scores_f32x16[key][half], scale2_f32x16,
                                                                     _mm512_loadu_ps(log_sum_exp2 + half * 16))));
            __m512 const score_gradient_f32x16 = nk_attention_backward_recenter_f32x16_skylake_(
                _mm512_maskz_mul_ps(visible_m16,
                                    _mm512_mul_ps(weight_f32x16, _mm512_sub_ps(products_f32x16[key][half],
                                                                               _mm512_loadu_ps(row_dots + half * 16))),
                                    scale_f32x16),
                weight_f32x16, gradient_rows + half * 16 * depth_padded, depth_padded, value_rows[key],
                output_rows + half * 16, depth, scale);
            _mm512_storeu_ps(weights + key * rows + half * 16, weight_f32x16);
            if (key < tile_live)
                _mm512_storeu_ps(score_gradients + (tile_first - key_first + key) * rows + half * 16,
                                 score_gradient_f32x16);
        }
    }
    nk_f32_t const *tile_score_gradients = score_gradients + (tile_first - key_first) * rows;
    // Dead keys read their own zero weights, so no path reads memory this call did not write
    nk_f32_t const *gradient_strips[4];
    for (nk_size_t key = 0; key < 4; key++)
        gradient_strips[key] = key < tile_live ? tile_score_gradients + key * rows : weights + key * rows;
    int const masked = !finite_rows && !nk_attention_backward_covered_serial_(visible_begin, visible_end, live_rows,
                                                                              tile_first, tile_first + tile_live);
    for (nk_size_t channel = 0; channel < depth_padded; channel += 32) {
        __mmask16 const channel0_m16 = nk_attention_channel_mask_skylake_(channel, depth);
        __mmask16 const channel1_m16 = channel + 16 < depth ? nk_attention_channel_mask_skylake_(channel + 16, depth)
                                                            : (__mmask16)0;
        nk_size_t const high_offset = channel + 16 < depth ? 16 : 0;
        __m512 value_gradients_f32x16[4][2], key_gradients_f32x16[4][2];
        for (nk_size_t key = 0; key < 4; key++) {
            // A dead key reads nothing through a zero mask at the last live key's rows
            nk_size_t const live_key = key < tile_live ? key : tile_live - 1;
            nk_f32_t const *value_row = value_gradient_rows + (tile_first + live_key) * gradient_stride_floats +
                                        channel;
            nk_f32_t const *key_row = key_gradient_rows + (tile_first + live_key) * gradient_stride_floats + channel;
            int const live = key < tile_live;
            value_gradients_f32x16[key][0] = _mm512_maskz_loadu_ps(live ? channel0_m16 : 0, value_row);
            value_gradients_f32x16[key][1] = _mm512_maskz_loadu_ps(live ? channel1_m16 : 0, value_row + high_offset);
            key_gradients_f32x16[key][0] = _mm512_maskz_loadu_ps(live ? channel0_m16 : 0, key_row);
            key_gradients_f32x16[key][1] = _mm512_maskz_loadu_ps(live ? channel1_m16 : 0, key_row + high_offset);
        }
        for (nk_size_t row = 0; masked && row < live_rows; row++) {
            __m512 const gradient0_f32x16 = _mm512_loadu_ps(gradient_rows + row * depth_padded + channel);
            __m512 const gradient1_f32x16 = _mm512_maskz_loadu_ps(
                channel1_m16 ? 0xFFFF : 0, gradient_rows + row * depth_padded + channel + high_offset);
            __m512 const query0_f32x16 = _mm512_loadu_ps(query_rows + row * depth_padded + channel);
            __m512 const query1_f32x16 = _mm512_maskz_loadu_ps(channel1_m16 ? 0xFFFF : 0,
                                                               query_rows + row * depth_padded + channel + high_offset);
            for (nk_size_t key = 0; key < tile_live; key++) {
                nk_i32_t const position = (nk_i32_t)(tile_first + key);
                if (position < visible_begin[row] || position >= visible_end[row]) continue;
                __m512 const weight_f32x16 = _mm512_set1_ps(weights[key * rows + row]);
                __m512 const score_gradient_f32x16 = _mm512_set1_ps(gradient_strips[key][row]);
                value_gradients_f32x16[key][0] = _mm512_fmadd_ps(weight_f32x16, gradient0_f32x16,
                                                                 value_gradients_f32x16[key][0]);
                value_gradients_f32x16[key][1] = _mm512_fmadd_ps(weight_f32x16, gradient1_f32x16,
                                                                 value_gradients_f32x16[key][1]);
                key_gradients_f32x16[key][0] = _mm512_fmadd_ps(score_gradient_f32x16, query0_f32x16,
                                                               key_gradients_f32x16[key][0]);
                key_gradients_f32x16[key][1] = _mm512_fmadd_ps(score_gradient_f32x16, query1_f32x16,
                                                               key_gradients_f32x16[key][1]);
            }
        }
        for (nk_size_t row = 0; !masked && row < live_rows; row++) {
            __m512 const gradient0_f32x16 = _mm512_loadu_ps(gradient_rows + row * depth_padded + channel);
            __m512 const gradient1_f32x16 = _mm512_maskz_loadu_ps(
                channel1_m16 ? 0xFFFF : 0, gradient_rows + row * depth_padded + channel + high_offset);
            __m512 const query0_f32x16 = _mm512_loadu_ps(query_rows + row * depth_padded + channel);
            __m512 const query1_f32x16 = _mm512_maskz_loadu_ps(channel1_m16 ? 0xFFFF : 0,
                                                               query_rows + row * depth_padded + channel + high_offset);
            for (nk_size_t key = 0; key < 4; key++) {
                __m512 const weight_f32x16 = _mm512_set1_ps(weights[key * rows + row]);
                __m512 const score_gradient_f32x16 = _mm512_set1_ps(gradient_strips[key][row]);
                value_gradients_f32x16[key][0] = _mm512_fmadd_ps(weight_f32x16, gradient0_f32x16,
                                                                 value_gradients_f32x16[key][0]);
                value_gradients_f32x16[key][1] = _mm512_fmadd_ps(weight_f32x16, gradient1_f32x16,
                                                                 value_gradients_f32x16[key][1]);
                key_gradients_f32x16[key][0] = _mm512_fmadd_ps(score_gradient_f32x16, query0_f32x16,
                                                               key_gradients_f32x16[key][0]);
                key_gradients_f32x16[key][1] = _mm512_fmadd_ps(score_gradient_f32x16, query1_f32x16,
                                                               key_gradients_f32x16[key][1]);
            }
        }
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_f32_t *value_row = value_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            nk_f32_t *key_row = key_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            _mm512_mask_storeu_ps(value_row, channel0_m16, value_gradients_f32x16[key][0]);
            _mm512_mask_storeu_ps(value_row + high_offset, channel1_m16, value_gradients_f32x16[key][1]);
            _mm512_mask_storeu_ps(key_row, channel0_m16, key_gradients_f32x16[key][0]);
            _mm512_mask_storeu_ps(key_row + high_offset, channel1_m16, key_gradients_f32x16[key][1]);
        }
    }
}

/** dQ of four block rows over keys @p range_begin up to @p range_end: the staged score gradients,
 *  one broadcast per row and key, times F32 key rows, 64 channels at a time. Unless @p finite_keys,
 *  a row adds only the keys it sees wherever one of the four misses some. */
NUMKONG_INLINE void nk_attention_backward_queries_f32x16x4_skylake_(
    nk_f32_t const *keys, nk_size_t row_values, nk_size_t key_first, nk_size_t range_begin, nk_size_t range_end,
    nk_size_t depth, nk_f32_t const *score_gradients, nk_size_t first_row, nk_f32_t *const query_gradient_rows[4],
    nk_i32_t const *visible_begin, nk_i32_t const *visible_end, int finite_keys) {
    nk_size_t const rows = nk_attention_backward_rows_skylake_k;
    nk_f32_t *live_row = 0;
    int masked = 0;
    for (nk_size_t row = 0; row < 4; row++) {
        if (!query_gradient_rows[row]) continue;
        live_row = query_gradient_rows[row];
        masked |= !finite_keys &&
                  (visible_begin[row] > (nk_i32_t)range_begin || visible_end[row] < (nk_i32_t)range_end);
    }
    if (!live_row) return;
    for (nk_size_t channel = 0; channel < depth; channel += 64) {
        __mmask16 channel_m16[4], cell_m16[16];
        nk_size_t part_offsets[4];
        nk_f32_t *cell_rows[16];
        __m512 accumulators_f32x16[16];
        for (nk_size_t part = 0; part < 4; part++) {
            int const live = channel + part * 16 < depth;
            channel_m16[part] = live ? nk_attention_channel_mask_skylake_(channel + part * 16, depth) : (__mmask16)0;
            part_offsets[part] = live ? part * 16 : 0;
        }
        // Dead rows read and write nothing through a zero mask over a live row
        for (nk_size_t cell = 0; cell < 16; cell++) {
            nk_f32_t *row = query_gradient_rows[cell / 4];
            cell_m16[cell] = row ? channel_m16[cell % 4] : (__mmask16)0;
            cell_rows[cell] = (row ? row : live_row) + channel + part_offsets[cell % 4];
            accumulators_f32x16[cell] = _mm512_maskz_loadu_ps(cell_m16[cell], cell_rows[cell]);
        }
        for (nk_size_t position = range_begin; position < range_end; position++) {
            nk_f32_t const *key_row = keys + (position - key_first) * row_values + channel;
            nk_f32_t const *gradients = score_gradients + (position - key_first) * rows + first_row;
            __m512 keys_f32x16[4];
            for (nk_size_t part = 0; part < 4; part++)
                keys_f32x16[part] = _mm512_maskz_loadu_ps(channel_m16[part], key_row + part_offsets[part]);
            for (nk_size_t cell = 0; !masked && cell < 16; cell++)
                accumulators_f32x16[cell] = _mm512_fmadd_ps(_mm512_set1_ps(gradients[cell / 4]), keys_f32x16[cell % 4],
                                                            accumulators_f32x16[cell]);
            for (nk_size_t cell = 0; masked && cell < 16; cell++)
                accumulators_f32x16[cell] = (nk_i32_t)position < visible_begin[cell / 4] ||
                                                    (nk_i32_t)position >= visible_end[cell / 4]
                                                ? accumulators_f32x16[cell]
                                                : _mm512_fmadd_ps(_mm512_set1_ps(gradients[cell / 4]),
                                                                  keys_f32x16[cell % 4], accumulators_f32x16[cell]);
        }
        for (nk_size_t cell = 0; cell < 16; cell++)
            _mm512_mask_storeu_ps(cell_rows[cell], cell_m16[cell], accumulators_f32x16[cell]);
    }
}

/** Transposes the block's padded F32 rows, @p depth_padded apart, into @p transposed. */
NUMKONG_INLINE void nk_attention_backward_transpose_f32_skylake_(nk_f32_t const *rows_values, nk_size_t depth_padded,
                                                                 nk_f32_t *transposed) {
    nk_size_t const rows = nk_attention_backward_rows_skylake_k;
    for (nk_size_t group = 0; group < rows; group += 16)
        for (nk_size_t channel = 0; channel < depth_padded; channel += 16) {
            __m512i lanes_b32x16[16];
            for (nk_size_t row = 0; row < 16; row++)
                lanes_b32x16[row] = _mm512_loadu_si512(rows_values + (group + row) * depth_padded + channel);
            nk_attention_transpose_b32x16x16_skylake_(lanes_b32x16);
            for (nk_size_t lane = 0; lane < 16; lane++)
                _mm512_storeu_si512(transposed + (channel + lane) * rows + group, lanes_b32x16[lane]);
        }
}

/** Stages one block row: its dO and Q as padded F32 rows, returning D = dO · O over @p depth. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_row_f32_skylake_(nk_f32_t const *output_gradient_row,
                                                               nk_f32_t const *output_row, nk_bf16_t const *query_row,
                                                               nk_size_t depth, nk_f32_t *gradient_staged,
                                                               nk_f32_t *query_staged) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    __m512 dot_f32x16 = _mm512_setzero_ps();
    for (nk_size_t channel = 0; channel < depth_padded; channel += 16) {
        __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel, depth);
        __m512 const gradient_f32x16 = _mm512_maskz_loadu_ps(channel_m16, output_gradient_row + channel);
        dot_f32x16 = _mm512_fmadd_ps(gradient_f32x16, _mm512_maskz_loadu_ps(channel_m16, output_row + channel),
                                     dot_f32x16);
        _mm512_storeu_ps(gradient_staged + channel, gradient_f32x16);
    }
    nk_attention_widen_bf16_skylake_(query_row, query_staged, depth, depth_padded);
    return nk_reduce_add_f32x16_skylake_(dot_f32x16);
}

/**
 *  @brief BF16 attention backward of task @p task_index over keys @p key_begin up to @p key_end,
 *      whose F32 rows start at @p keys and @p values, @p row_values apart, adding into gradients
 *      zeroed by @c nk_attention_backward_zero_skylake_.
 *
 *  Blocks of 32 rows walk the task's heads and rows in order, each against key tiles of its band:
 *  Sᵀ and dPᵀ broadcast key and value channels over transposed Q and dO, dV and dK add over the
 *  block's rows, and dQ adds over the staged score gradients of the whole range.
 */
NUMKONG_INLINE void nk_attention_backward_keys_f32_skylake_(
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
    nk_size_t const rows = nk_attention_backward_rows_skylake_k,
                    depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_f32_t *queries_transposed = scratch, *gradients_transposed = queries_transposed + depth_padded * rows;
    nk_f32_t *query_rows = gradients_transposed + depth_padded * rows,
             *gradient_rows = query_rows + rows * depth_padded;
    nk_f32_t *weights = gradient_rows + rows * depth_padded;
    nk_f32_t *score_gradients = weights + nk_attention_backward_keys_skylake_k * rows;
    nk_f32_t *log_sum_exp2 = score_gradients + nk_attention_panel_skylake_k * rows, *row_dots = log_sum_exp2 + rows;
    nk_i32_t *visible_begin = (nk_i32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_size_t const block_rows_total = head_group_size * row_count;
    int const finite_keys = nk_attention_backward_finite_f32_skylake_(keys, (key_end - key_begin) * row_values);
    for (nk_size_t block_first = 0; block_first < block_rows_total; block_first += rows) {
        nk_size_t const live_rows = block_rows_total - block_first < rows ? block_rows_total - block_first : rows;
        nk_size_t range_begin = key_end, range_end = key_begin;
        nk_f32_t *query_gradient_rows[nk_attention_backward_rows_skylake_k];
        nk_f32_t const *output_rows[nk_attention_backward_rows_skylake_k];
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
                nk_attention_zero_row_skylake_(query_row, depth_padded),
                    nk_attention_zero_row_skylake_(gradient_row, depth_padded);
                continue;
            }
            row_dots[row] = nk_attention_backward_row_f32_skylake_(
                output_gradient + first_output, output + first_output,
                (nk_bf16_t const *)((nk_byte_t const *)queries + token * query_stride) + head_index * depth, depth,
                gradient_row, query_row);
            log_sum_exp2[row] = log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_;
            query_gradient_rows[row] = query_gradient + token * query_gradient_stride_floats + head_index * depth;
            output_rows[row] = output + first_output;
            if (visible_first < range_begin) range_begin = visible_first;
            if (visible_last > range_end) range_end = visible_last;
            visible_begin[row] = (nk_i32_t)visible_first, visible_end[row] = (nk_i32_t)visible_last;
        }
        nk_attention_backward_transpose_f32_skylake_(query_rows, depth_padded, queries_transposed);
        nk_attention_backward_transpose_f32_skylake_(gradient_rows, depth_padded, gradients_transposed);
        if (range_begin >= range_end) continue;
        int const finite_rows = nk_attention_backward_finite_f32_skylake_(query_rows, 2 * rows * depth_padded);
        for (nk_size_t tile_first = range_begin; tile_first < range_end;
             tile_first += nk_attention_backward_keys_skylake_k) {
            nk_size_t const tile_live = range_end - tile_first < nk_attention_backward_keys_skylake_k
                                            ? range_end - tile_first
                                            : nk_attention_backward_keys_skylake_k;
            nk_attention_backward_tile_f32x16x2_skylake_(
                keys, values, row_values, tile_first, tile_live, key_begin, depth, live_rows, queries_transposed,
                gradients_transposed, query_rows, gradient_rows, log_sum_exp2, row_dots, visible_begin, visible_end,
                output_rows, scale, scale2, weights, score_gradients, key_gradient + first_gradient,
                value_gradient + first_gradient, gradient_stride_floats, finite_rows);
        }
        for (nk_size_t row = 0; row < live_rows; row += 4) {
            nk_f32_t *const four_rows[4] = {query_gradient_rows[row], query_gradient_rows[row + 1],
                                            query_gradient_rows[row + 2], query_gradient_rows[row + 3]};
            nk_attention_backward_queries_f32x16x4_skylake_(keys, row_values, key_begin, range_begin, range_end, depth,
                                                            score_gradients, row, four_rows, visible_begin + row,
                                                            visible_end + row, finite_keys);
        }
    }
}

/** Unpacks each panel of keys into padded F32 rows and runs the AVX-512 backward over it. */
NUMKONG_INLINE void nk_attention_backward_bf16_skylake_(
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
    nk_size_t const row_values = nk_size_round_up_to_multiple_(depth, 16);
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_skylake_k * row_values;
    nk_f32_t *scratch = values + nk_attention_panel_skylake_k * row_values;
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const head_bytes = slot_positions * row_values * sizeof(nk_bf16_t);
        nk_byte_t const *keys_head = payload_base + payload_offsets[segment_index] +
                                     task_index % key_value_head_count * head_bytes;
        nk_byte_t const *values_head = keys_head + key_value_head_count * head_bytes;
        nk_attention_backward_zero_skylake_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                            depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                            task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index];
             key_begin += nk_attention_panel_skylake_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_skylake_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_skylake_k;
            nk_attention_unpack_bf16_skylake_(keys_head, values_head, depth, key_begin, key_end, keys, values);
            nk_attention_backward_keys_f32_skylake_(queries, key_value_packed, keys, values, row_values, output,
                                                    output_gradient, log_sum_exp, query_gradient, key_gradient,
                                                    value_gradient, head_count, depth, query_offsets, query_stride,
                                                    output_stride, query_gradient_stride, key_value_gradient_stride,
                                                    scale, band, task_index, key_begin, key_end, scratch);
        }
    }
}

/** E4M3 attention over F16 planes: per query row, panel-flash with an exact online correction. */
NUMKONG_INLINE void nk_attention_packed_e4m3_skylake_(                                               //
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
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 16);
    nk_size_t const plane_row_bytes = depth_padded * sizeof(nk_f16_t);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)
    nk_size_t const panel_width = nk_attention_panel_skylake_k;

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_f32_t query_row[nk_attention_depth_chunk_skylake_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_skylake_k];

    for (nk_size_t head_index = 0; head_index < head_count && tasks_begin < tasks_end; head_index++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head_index) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head_index) / head_count;
        for (nk_size_t segment_index = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment_index < segment_count && query_offsets[segment_index] < token_end; segment_index++) {
            nk_size_t const query_first = query_offsets[segment_index], query_end = query_offsets[segment_index + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment_index];
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const plane_bytes = slot_positions * plane_row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_index] +
                                     (head_index / head_group_size) * plane_bytes;
            char const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_index = row_begin; row_index < row_end; row_index++) {
                char const *query_source = (char const *)queries + (query_first + row_index) * query_stride +
                                           head_index * depth * sizeof(nk_e4m3_t);
                nk_size_t const token = query_first + row_index;
                nk_f32_t *output_row = output + token * output_stride_floats + head_index * depth;
                nk_attention_zero_row_skylake_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &key_begin,
                                            &key_end);

                for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
                    nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width
                                                                                          : (key_end - panel_start);
                    nk_attention_scores_panel_e4m3_skylake_(query_source, query_row, scores,
                                                            keys_plane + panel_start * plane_row_bytes, panel_length,
                                                            depth, depth_padded, plane_row_bytes);
                    nk_f32_t const correction = nk_attention_softmax_panel_skylake_(scores, panel_length, scale2,
                                                                                    &running_max2, &running_sum);
                    nk_attention_scale_row_skylake_(output_row, depth, correction);
                    nk_attention_weighted_sum_e4m3_skylake_(output_row, scores,
                                                            values_plane + panel_start * plane_row_bytes, panel_length,
                                                            depth, plane_row_bytes);
                }

                nk_attention_scale_row_skylake_(output_row, depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_index] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                    running_sum);
            }
        }
    }
}

#if NUMKONG_TARGET_SKYLAKE
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_size_skylake_(key_value_head_count, depth, token_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_skylake(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_skylake(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_bf16_skylake_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                    key_stride, value_stride, key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_bf16_t const *keys, nk_size_t key_stride,
                                                         nk_bf16_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_skylake_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_bf16_skylake_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_skylake(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_skylake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_skylake_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_bf16_skylake_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                      depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                      tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_skylake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_skylake_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_skylake_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_bf16_skylake_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                        key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                        output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                        tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_skylake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_skylake_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_size_skylake_(key_value_head_count, depth, token_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_skylake(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_skylake(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_e4m3_skylake_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                    key_stride, value_stride, key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_skylake(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_e4m3_t const *keys, nk_size_t key_stride,
                                                         nk_e4m3_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_skylake_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_e4m3_skylake_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_skylake(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_skylake(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_skylake_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_e4m3_skylake_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                      depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                      tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_f32_skylake(nk_f32_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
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
        nk_f32_t const *x_row = (nk_f32_t const *)((unsigned char const *)x + r * x_stride);
        nk_f32_t *y_row = (nk_f32_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t h = 0; h != head_count; ++h) {
            nk_f32_t const *x_base = x_row + h * depth;
            nk_f32_t *y_base = y_row + h * depth;
            nk_size_t i = 0;
            for (; i + 16 <= half_depth; i += 16) {
                __m512 low_f32x16 = _mm512_loadu_ps(x_base + i);
                __m512 high_f32x16 = _mm512_loadu_ps(x_base + i + half_depth);
                __m512 cos_f32x16 = _mm512_loadu_ps(cos_row + i), sin_f32x16 = _mm512_loadu_ps(sin_row + i);
                _mm512_storeu_ps(y_base + i,
                                 _mm512_fmsub_ps(low_f32x16, cos_f32x16, _mm512_mul_ps(high_f32x16, sin_f32x16)));
                _mm512_storeu_ps(y_base + i + half_depth,
                                 _mm512_fmadd_ps(low_f32x16, sin_f32x16, _mm512_mul_ps(high_f32x16, cos_f32x16)));
            }
            if (i < half_depth) {
                __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)(half_depth - i));
                __m512 low_f32x16 = _mm512_maskz_loadu_ps(mask_m16, x_base + i);
                __m512 high_f32x16 = _mm512_maskz_loadu_ps(mask_m16, x_base + i + half_depth);
                __m512 cos_f32x16 = _mm512_maskz_loadu_ps(mask_m16, cos_row + i);
                __m512 sin_f32x16 = _mm512_maskz_loadu_ps(mask_m16, sin_row + i);
                _mm512_mask_storeu_ps(y_base + i, mask_m16,
                                      _mm512_fmsub_ps(low_f32x16, cos_f32x16, _mm512_mul_ps(high_f32x16, sin_f32x16)));
                _mm512_mask_storeu_ps(y_base + i + half_depth, mask_m16,
                                      _mm512_fmadd_ps(low_f32x16, sin_f32x16, _mm512_mul_ps(high_f32x16, cos_f32x16)));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_bf16_skylake(nk_bf16_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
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
        nk_bf16_t const *x_row = (nk_bf16_t const *)((unsigned char const *)x + r * x_stride);
        nk_bf16_t *y_row = (nk_bf16_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t h = 0; h != head_count; ++h) {
            nk_bf16_t const *x_base = x_row + h * depth;
            nk_bf16_t *y_base = y_row + h * depth;
            nk_size_t i = 0;
            for (; i + 16 <= half_depth; i += 16) {
                nk_b512_vec_t low_vec, high_vec;
                nk_load_bf16x16_to_f32x16_skylake_(x_base + i, &low_vec);
                nk_load_bf16x16_to_f32x16_skylake_(x_base + i + half_depth, &high_vec);
                __m512 low_f32x16 = low_vec.zmm_ps;
                __m512 high_f32x16 = high_vec.zmm_ps;
                __m512 cos_f32x16 = _mm512_loadu_ps(cos_row + i), sin_f32x16 = _mm512_loadu_ps(sin_row + i);
                _mm256_storeu_si256((__m256i *)(y_base + i),
                                    nk_f32x16_to_bf16x16_skylake_(_mm512_fmsub_ps(
                                        low_f32x16, cos_f32x16, _mm512_mul_ps(high_f32x16, sin_f32x16))));
                _mm256_storeu_si256((__m256i *)(y_base + i + half_depth),
                                    nk_f32x16_to_bf16x16_skylake_(_mm512_fmadd_ps(
                                        low_f32x16, sin_f32x16, _mm512_mul_ps(high_f32x16, cos_f32x16))));
            }
            if (i < half_depth) {
                nk_size_t remaining = half_depth - i;
                __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
                nk_b512_vec_t low_vec, high_vec;
                nk_partial_load_bf16x16_to_f32x16_skylake_(x_base + i, &low_vec, remaining);
                nk_partial_load_bf16x16_to_f32x16_skylake_(x_base + i + half_depth, &high_vec, remaining);
                __m512 low_f32x16 = low_vec.zmm_ps;
                __m512 high_f32x16 = high_vec.zmm_ps;
                __m512 cos_f32x16 = _mm512_maskz_loadu_ps(mask_m16, cos_row + i);
                __m512 sin_f32x16 = _mm512_maskz_loadu_ps(mask_m16, sin_row + i);
                _mm256_mask_storeu_epi16((void *)(y_base + i), mask_m16,
                                         nk_f32x16_to_bf16x16_skylake_(_mm512_fmsub_ps(
                                             low_f32x16, cos_f32x16, _mm512_mul_ps(high_f32x16, sin_f32x16))));
                _mm256_mask_storeu_epi16((void *)(y_base + i + half_depth), mask_m16,
                                         nk_f32x16_to_bf16x16_skylake_(_mm512_fmadd_ps(
                                             low_f32x16, sin_f32x16, _mm512_mul_ps(high_f32x16, cos_f32x16))));
            }
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_rope_e4m3_skylake(nk_e4m3_t const *x, nk_f32_t const *cos, nk_f32_t const *sin,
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
        nk_e4m3_t const *x_row = (nk_e4m3_t const *)((unsigned char const *)x + r * x_stride);
        nk_e4m3_t *y_row = (nk_e4m3_t *)((unsigned char *)y + r * y_stride);
        for (nk_size_t h = 0; h != head_count; ++h) {
            nk_e4m3_t const *x_base = x_row + h * depth;
            nk_e4m3_t *y_base = y_row + h * depth;
            nk_size_t i = 0;
            for (; i + 16 <= half_depth; i += 16) {
                nk_b512_vec_t low_vec, high_vec;
                nk_load_e4m3x16_to_f32x16_skylake_(x_base + i, &low_vec);
                nk_load_e4m3x16_to_f32x16_skylake_(x_base + i + half_depth, &high_vec);
                __m512 low_f32x16 = low_vec.zmm_ps;
                __m512 high_f32x16 = high_vec.zmm_ps;
                __m512 cos_f32x16 = _mm512_loadu_ps(cos_row + i), sin_f32x16 = _mm512_loadu_ps(sin_row + i);
                _mm_storeu_si128((__m128i *)(y_base + i),
                                 nk_f32x16_to_e4m3x16_skylake_(
                                     _mm512_fmsub_ps(low_f32x16, cos_f32x16, _mm512_mul_ps(high_f32x16, sin_f32x16))));
                _mm_storeu_si128((__m128i *)(y_base + i + half_depth),
                                 nk_f32x16_to_e4m3x16_skylake_(
                                     _mm512_fmadd_ps(low_f32x16, sin_f32x16, _mm512_mul_ps(high_f32x16, cos_f32x16))));
            }
            if (i < half_depth) {
                nk_size_t remaining = half_depth - i;
                __mmask16 mask_m16 = (__mmask16)_bzhi_u32(0xFFFFu, (unsigned)remaining);
                nk_b512_vec_t low_vec, high_vec;
                nk_partial_load_e4m3x16_to_f32x16_skylake_(x_base + i, &low_vec, remaining);
                nk_partial_load_e4m3x16_to_f32x16_skylake_(x_base + i + half_depth, &high_vec, remaining);
                __m512 low_f32x16 = low_vec.zmm_ps;
                __m512 high_f32x16 = high_vec.zmm_ps;
                __m512 cos_f32x16 = _mm512_maskz_loadu_ps(mask_m16, cos_row + i);
                __m512 sin_f32x16 = _mm512_maskz_loadu_ps(mask_m16, sin_row + i);
                _mm_mask_storeu_epi8((void *)(y_base + i), mask_m16,
                                     nk_f32x16_to_e4m3x16_skylake_(_mm512_fmsub_ps(
                                         low_f32x16, cos_f32x16, _mm512_mul_ps(high_f32x16, sin_f32x16))));
                _mm_mask_storeu_epi8((void *)(y_base + i + half_depth), mask_m16,
                                     nk_f32x16_to_e4m3x16_skylake_(_mm512_fmadd_ps(
                                         low_f32x16, sin_f32x16, _mm512_mul_ps(high_f32x16, cos_f32x16))));
            }
        }
    }
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_SKYLAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SKYLAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_ATTENTION_SKYLAKE_H
