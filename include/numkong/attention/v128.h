/**
 *  @file include/numkong/attention/v128.h
 *  @author Ash Vardanian
 *  @date September 12, 2026
 *  @brief Ragged attention packing for WASM with SIMD128.
 *
 *  @sa c/numkong/attention.h
 *
 *  Portable 128-bit packing side of the WebAssembly backend: the packed-KV layout, its size, and
 *  the raw strided-row repack. Storage follows the <tt>attention/haswell.h</tt> conventions exactly: BF16,
 *  E4M3, and I8 stay in their source encoding at rest — packing is a raw strided-row copy with
 *  channels zero-padded to a multiple of 8. The pack and compute entries over that layout live in
 *  <tt>attention/v128relaxed.h</tt>, the only capability that reads it.
 */
#ifndef NUMKONG_ATTENTION_V128_H
#define NUMKONG_ATTENTION_V128_H

#if NUMKONG_ARCH_WASM_
#if NUMKONG_ARCH_WASM_V128_

#include <wasm_simd128.h>

#include "numkong/attention/serial.h" // shared packed-KV header/directory, width-agnostic fallback
#include "numkong/cast/v128.h"        // `nk_bf16x4_to_f32x4_v128_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("simd128"))), apply_to = function)
#endif

enum {

    /** KV panel width in positions; the F32 score row (2 KB) stays L1-resident. */
    nk_attention_panel_v128_k = 512,

    /** Deepest head this backend handles in scratch; deeper heads route to the serial kernel. */
    nk_attention_max_depth_v128_k = 256,
};

NUMKONG_INLINE v128_t nk_attention_load_bf16x4_v128_(void const *plane_chunk) {
    nk_b64_vec_t raw_vec;
    raw_vec.u64 = *(nk_u64_t const *)plane_chunk;
    return nk_bf16x4_to_f32x4_v128_(raw_vec).v128;
}

/** Bytes of a pack whose planes keep the source encoding, like the dots family. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_v128_(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_size_t token_count, nk_size_t segment_count,
                                                      nk_size_t element_bytes) {
    return nk_attention_pack_bound_serial_(key_value_head_count, token_count, segment_count, 1,
                                           nk_size_round_up_to_multiple_(depth, 8) * element_bytes);
}

/** Copies @p row_bytes of @p source into @p destination in 16-byte chunks, zeroing it up to
 *  @p padded_row_bytes. */
NUMKONG_INLINE void nk_attention_copy_row_v128_(void const *source, void *destination, nk_size_t row_bytes,
                                                nk_size_t padded_row_bytes) {
    nk_byte_t const *source_bytes = (nk_byte_t const *)source;
    nk_byte_t *destination_bytes = (nk_byte_t *)destination;
    nk_size_t byte_idx = 0;
    for (; byte_idx + 16 <= row_bytes; byte_idx += 16)
        wasm_v128_store(destination_bytes + byte_idx, wasm_v128_load(source_bytes + byte_idx));
    for (; byte_idx < row_bytes; byte_idx++) destination_bytes[byte_idx] = source_bytes[byte_idx];
    for (; byte_idx < padded_row_bytes; byte_idx++) destination_bytes[byte_idx] = 0;
}

/** Raw strided-row repack, recording the packing @p capability: source encoding is preserved,
 *  tails zero-padded, 16-byte chunks. */
NUMKONG_INLINE void nk_attention_pack_v128_(                               //
    void const *keys, void const *values, nk_size_t element_bytes,         //
    nk_size_t key_value_head_count, nk_size_t depth,                       //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,              //
    nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride, //
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_capability_t capability) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 8);
    nk_size_t const row_bytes = depth * element_bytes;
    nk_size_t const padded_row_bytes = depth_padded * element_bytes;
    nk_attention_pack_directory_serial_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, tasks_begin, 1, padded_row_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_serial_(segment_count);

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
            char const *keys_row = (char const *)keys + (position_first + position_idx) * key_stride +
                                   key_value_head_idx * row_bytes;
            char const *values_row = (char const *)values + (position_first + position_idx) * value_stride +
                                     key_value_head_idx * row_bytes;
            nk_attention_copy_row_v128_(keys_row, keys_plane + position_idx * padded_row_bytes, row_bytes,
                                        padded_row_bytes);
            nk_attention_copy_row_v128_(values_row, values_plane + position_idx * padded_row_bytes, row_bytes,
                                        padded_row_bytes);
        }
    }
}

/** Appends raw rows of @p element_bytes scalars to a pack of @c nk_attention_pack_v128_, after each
 *  segment's keys. */
NUMKONG_INLINE void nk_attention_append_v128_(void const *keys, void const *values, nk_size_t element_bytes,
                                              nk_u32_t const *append_counts, nk_size_t key_stride,
                                              nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                              nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const row_bytes = depth * element_bytes,
                    padded_row_bytes = nk_size_round_up_to_multiple_(depth, 8) * element_bytes;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, padded_row_bytes, &row_segment, &first_row);
        for (nk_size_t row_index = 0; row_index < task.rows; row_index++) {
            nk_size_t const source = task.first_row + row_index, position = task.length + row_index;
            nk_attention_copy_row_v128_((nk_byte_t const *)keys + source * key_stride + task.key_value_head * row_bytes,
                                        task.keys_plane + position * padded_row_bytes, row_bytes, padded_row_bytes);
            nk_attention_copy_row_v128_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * row_bytes,
                task.values_plane + position * padded_row_bytes, row_bytes, padded_row_bytes);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_WASM_V128_
#endif // NUMKONG_ARCH_WASM_
#endif // NUMKONG_ATTENTION_V128_H
