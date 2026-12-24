/**
 *  @file include/numkong/attention/serial.h
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Serial (SIMD-free) ragged attention baseline.
 *
 *  @sa c/numkong/attention.h
 *
 *  Width-agnostic reference implementation of the ragged scaled-dot-product attention family: any
 *  <tt>depth ≥ 1</tt>, any segment lengths, GQA/MQA, the same base-2 softmax formulation and the same
 *  [tasks_begin, tasks_end) windows over the flat @b [query_tokens,heads] grid as the SIMD
 *  backends, under any band of visible keys.
 *
 *  @section attention_serial_roles Roles in the Family
 *
 *  1. Ground truth for every SIMD backend's conformance tests.
 *  2. Final runtime-dispatch fallback on CPUs without any compiled SIMD target.
 *  3. Fallback for shapes outside a SIMD backend's fast-path envelope (<tt>depth > 256</tt>), invoked from
 *     those backends so pack and attention always agree on the packed-buffer format.
 *
 *  @section attention_serial_layout Packed Layout
 *
 *  This file also owns the family-shared packed-KV header and offsets layout:
 *
 *  @verbatim
 *  [64 B header]
 *  [directory: u64 payload_offsets[S] + u32 key_offsets[S+1] + u32 key_lengths[S], 64-byte padded]
 *  [per-backend payload]
 *  @endverbatim
 *
 *  The payload is backend-opaque; serial stores K and V as plain F32 row-major planes
 *  <tt>[key_value_head][position][channel]</tt> per segment, so both input dtypes — BF16, E4M3 — share one
 *  compute path after per-element conversion at pack.
 *
 *  @section attention_serial_slots Slot Planes
 *
 *  Every backend sizes a segment's planes by its slot, <tt>key_offsets[s + 1] − key_offsets[s]</tt>
 *  positions rounded up to the backend's position multiple, rather than by its length, so payload
 *  offsets sum slots and the pack's size bound counts slot positions. A pack writes the segment's
 *  <tt>key_lengths[s]</tt> rows and zeroes the rest of each plane, and readers read that many rows and
 *  step planes by the slot. An append writes new rows after them in place, then advances the stored
 *  length with the task of the segment's last K/V head, clipping at the slot and setting the
 *  header's @c overflowed word. With null @p key_lengths every slot is full, and the layout matches
 *  the length-sized one.
 *
 *  @section attention_serial_scaled Block-Scaled Planes
 *
 *  NVFP4 planes hold each element times its UE4M3 block scale, which F32 keeps exactly, and the
 *  header keeps both tensor scales. MX planes hold each element times its UE8M0 block scale rebased
 *  by the plane's largest finite block exponent less 31, kept in a 64-byte padded
 *  <tt>i8 plane_exponents[S][2][H]</tt> table past the bound of the planes. A plane whose block exponents
 *  span more than 89 binades, or that holds a NaN scale, keeps −128 there instead, and each of its
 *  rows starts with the row's raw codes, then its scale codes. Scores sum each query block in F32
 *  and add the blocks into a wide sum, so query scales of any spread round once.
 *
 *  Like all serial kernels, it avoids libm: the base-2 exponent uses the same degree-4 polynomial
 *  and the same denormal-avoiding clamp as the AVX-512 helper, so serial and vector paths agree to
 *  polynomial precision.
 *
 *  @sa nk_f32_exp2_serial_
 *
 *  @section attention_serial_i8 I8 Weight Quantization
 *
 *  The I8 path keeps scores exact in I32 integer arithmetic and quantizes softmax weights to U8 as
 *  round(255 · 2^(s₂ − m₂)); the max-scoring position always lands on 255, so the weight sum can
 *  never be zero. Normalizing by that sum cancels the 255, so no descale constant remains.
 */
#ifndef NUMKONG_ATTENTION_SERIAL_H
#define NUMKONG_ATTENTION_SERIAL_H

#include <float.h> // `FLT_MAX_EXP`

#include "numkong/types.h"              // `nk_e4m3_t`
#include "numkong/capabilities.h"       // `nk_capability_t`
#include "numkong/scalar/serial.h"      // `nk_f32_exp2_serial_`, `NUMKONG_F32_LOG2E_`
#include "numkong/cast/serial.h"        // `nk_bf16_to_f32_serial_`, `nk_e4m3_to_f32_serial_`
#include "numkong/probability/serial.h" // `nk_f32_log_serial_`
#include "numkong/dots/serial.h"        // `nk_cross_wide_add_serial_`, `nk_cross_scaled_exact_wide_mxfp4_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

/*  GCC inlines a helper only into callers whose targets include its own, so serial code builds at
 *  the Armv8-A floor. */
#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC push_options
#pragma GCC target("arch=armv8-a")
#endif

/** Packed ragged KV cache header (64 bytes), shared by all attention backends. Followed by the
 *  segment directory; the payload beyond it is backend-specific. */
typedef struct {

    /** Number of K/V heads, ≤ query heads for GQA. */
    nk_u32_t key_value_head_count;

    /** Head dimension the buffer was packed for. */
    nk_u32_t depth;

    /** Number of independent segments packed. */
    nk_u32_t segments;

    /** The tensor scales of NVFP4 keys and values, zero for every other dtype. */
    nk_f32_t key_tensor_scale, value_tensor_scale;

    /** Nonzero once a GPU append clipped rows at a full slot; every pack writes it zero. */
    nk_u32_t overflowed;

    /** Finished blocks of the running GPU append, zero between appends and in every new pack. */
    nk_u32_t append_ticket;

    /** Nonzero once any append since the pack left out NVFP4 rows under other tensor scales than
     *  the pack's; only a pack writes it zero. */
    nk_u32_t mismatched;

    /** Nonzero while the running GPU append leaves its rows out, zero between appends and in every
     *  new pack. */
    nk_u32_t append_refused;

    /** Zeroed; pads the header to 64 bytes. */
    nk_u32_t reserved[5];

    /** The capability that packed the buffer, which every consumer checks. */
    nk_capability_t capability;
} nk_attention_packed_header_t;

nk_static_assert_(sizeof(nk_attention_packed_header_t) == 64, nk_attention_packed_header_t_must_be_64_bytes);

/** Directory size in bytes, 64-byte padded: @p segment_count u64 payload offsets, @p segment_count
 *  + 1 u32 key offsets, then @p segment_count u32 key lengths. */
NUMKONG_INLINE nk_size_t nk_attention_pack_directory_size_(nk_size_t segment_count) NUMKONG_STREAMABLE_ {
    return nk_size_round_up_to_multiple_(segment_count * sizeof(nk_u64_t) + (2 * segment_count + 1) * sizeof(nk_u32_t),
                                         64);
}

/** The pack's payload offsets, one per segment, in bytes from the start of the payload. */
NUMKONG_CONSTEXPR nk_u64_t const *nk_attention_packed_payload_offsets_(void const *key_value_packed)
    NUMKONG_STREAMABLE_ {
    return (nk_u64_t const *)((char const *)key_value_packed + sizeof(nk_attention_packed_header_t));
}

/** The pack's @p segment_count + 1 key slot boundaries. */
NUMKONG_CONSTEXPR nk_u32_t const *nk_attention_packed_key_offsets_(void const *key_value_packed,
                                                                   nk_size_t segment_count) NUMKONG_STREAMABLE_ {
    return (nk_u32_t const *)(nk_attention_packed_payload_offsets_(key_value_packed) + segment_count);
}

/** The pack's @p segment_count key counts, one per segment. */
NUMKONG_CONSTEXPR nk_u32_t const *nk_attention_packed_key_lengths_(void const *key_value_packed,
                                                                   nk_size_t segment_count) NUMKONG_STREAMABLE_ {
    return nk_attention_packed_key_offsets_(key_value_packed, segment_count) + segment_count + 1;
}

/** Positions segment @p segment_idx's planes hold: its slot between consecutive @p key_offsets. */
NUMKONG_CONSTEXPR nk_size_t nk_attention_pack_slot_serial_(nk_u32_t const *key_offsets,
                                                           nk_size_t segment_idx) NUMKONG_STREAMABLE_ {
    return key_offsets[segment_idx + 1] - key_offsets[segment_idx];
}

/** Keys of segment @p segment_idx at pack time: its @p key_lengths entry, or its slot if null. */
NUMKONG_CONSTEXPR nk_size_t nk_attention_pack_key_count_serial_(nk_u32_t const *key_offsets,
                                                                nk_u32_t const *key_lengths,
                                                                nk_size_t segment_idx) NUMKONG_STREAMABLE_ {
    return key_lengths ? key_lengths[segment_idx] : key_offsets[segment_idx + 1] - key_offsets[segment_idx];
}

/** Whether the counts fit the header's u32 fields and the slots are ordered and hold their keys. */
NUMKONG_INLINE nk_status_t nk_attention_pack_validate_(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count) {
    if (key_value_head_count > NUMKONG_U32_MAX || depth > NUMKONG_U32_MAX || segment_count > NUMKONG_U32_MAX)
        return nk_unexpected_dimensions_k;
    for (nk_size_t segment_idx = 0; segment_idx < segment_count; segment_idx++) {
        nk_size_t const slot_end = key_offsets[segment_idx + 1];
        if (key_offsets[segment_idx] > slot_end) return nk_unexpected_dimensions_k;
        if (key_lengths && (nk_size_t)key_offsets[segment_idx] + key_lengths[segment_idx] > slot_end)
            return nk_unexpected_dimensions_k;
    }
    return nk_success_k;
}

/** Payload bytes of a segment of @p positions slot positions, as every backend's directory sums
 *  them: the K and V planes of every head, each padded to @p position_multiple positions of
 *  @p unit_bytes bytes each. */
NUMKONG_CONSTEXPR nk_u64_t nk_attention_pack_segment_bytes_serial_(nk_size_t positions, nk_size_t key_value_head_count,
                                                                   nk_size_t position_multiple,
                                                                   nk_size_t unit_bytes) NUMKONG_STREAMABLE_ {
    return 2 * key_value_head_count * (nk_u64_t)nk_size_round_up_to_multiple_(positions, position_multiple) *
           unit_bytes;
}

/** Bytes enough for a pack of @p segment_count segments whose slots hold @p token_count positions
 *  however they split: header, directory, and the K and V planes of every head, each segment padded
 *  to @p position_multiple positions of @p unit_bytes, which pads it by at most one less. */
NUMKONG_INLINE nk_size_t nk_attention_pack_bound_(nk_size_t key_value_head_count, nk_size_t token_count,
                                                  nk_size_t segment_count, nk_size_t position_multiple,
                                                  nk_size_t unit_bytes) NUMKONG_STREAMABLE_ {
    nk_size_t const positions = token_count + segment_count * (position_multiple - 1);
    return sizeof(nk_attention_packed_header_t) + nk_attention_pack_directory_size_(segment_count) +
           2 * key_value_head_count * positions * unit_bytes;
}

/**
 *  @brief Writes the family-shared packed-KV header and directory, recording the packing
 *      @p capability, when the window starts at task 0.
 *
 *  The one place a null @p key_lengths resolves to the slot widths. No other window reads the
 *  directory: each sums @c nk_attention_pack_segment_bytes_serial_ over the segments before its
 *  own, so windows run in any order, like @c nk_dots_pack ones.
 */
NUMKONG_INLINE void nk_attention_pack_directory_(void *key_value_packed, nk_size_t key_value_head_count,
                                                 nk_size_t depth, nk_u32_t const *key_offsets,
                                                 nk_u32_t const *key_lengths, nk_size_t segment_count,
                                                 nk_size_t tasks_begin, nk_size_t position_multiple,
                                                 nk_size_t unit_bytes, nk_capability_t capability) {
    if (tasks_begin != 0) return;
    // Zero the whole directory, header plus the table including its 64-byte-aligned tail, so the
    // packed blob is a pure function of its inputs, with no allocator garbage in the unwritten
    // slack. The per-segment payload planes are zero-filled by each backend, so this makes the pack
    // hermetic and the caller need not pre-zero the buffer.

    nk_size_t const directory_bytes = sizeof(nk_attention_packed_header_t) +
                                      nk_attention_pack_directory_size_(segment_count);
    char *packed_bytes = (char *)key_value_packed;
    for (nk_size_t byte_index = 0; byte_index < directory_bytes; byte_index++) packed_bytes[byte_index] = 0;
    nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)key_value_packed;
    header->key_value_head_count = (nk_u32_t)key_value_head_count;
    header->depth = (nk_u32_t)depth;
    header->segments = (nk_u32_t)segment_count;
    header->capability = capability;
    nk_u64_t *payload_offsets = (nk_u64_t *)((char *)key_value_packed + sizeof(*header));
    nk_u32_t *offsets_copy = (nk_u32_t *)(payload_offsets + segment_count);
    nk_u32_t *lengths_copy = offsets_copy + segment_count + 1;
    nk_u64_t running = 0;
    for (nk_size_t segment_idx = 0; segment_idx < segment_count; segment_idx++) {
        payload_offsets[segment_idx] = running;
        offsets_copy[segment_idx] = key_offsets[segment_idx];
        lengths_copy[segment_idx] = (nk_u32_t)nk_attention_pack_key_count_serial_(key_offsets, key_lengths,
                                                                                  segment_idx);
        running += nk_attention_pack_segment_bytes_serial_(nk_attention_pack_slot_serial_(key_offsets, segment_idx),
                                                           key_value_head_count, position_multiple, unit_bytes);
    }
    offsets_copy[segment_count] = key_offsets[segment_count];
    // The slack past the used payload, up to the size bound, is zeroed too.
    nk_size_t const bound_bytes = nk_attention_pack_bound_(key_value_head_count,
                                                           key_offsets[segment_count] - key_offsets[0], segment_count,
                                                           position_multiple, unit_bytes);
    for (nk_size_t byte_index = directory_bytes + running; byte_index < bound_bytes; byte_index++)
        packed_bytes[byte_index] = 0;
}

/** Zeroes rows @p begin to @p end of @p plane, @p unit_bytes each. */
NUMKONG_INLINE void nk_attention_pack_zero_rows_serial_(void *plane, nk_size_t begin, nk_size_t end,
                                                        nk_size_t unit_bytes) {
    nk_byte_t *bytes = (nk_byte_t *)plane;
    for (nk_size_t byte = begin * unit_bytes; byte < end * unit_bytes; byte++) bytes[byte] = 0;
}

/** One task of an append: its segment and K/V head, the segment's slot positions and stored
 *  length, the rows it writes after them, clipped at the slot, the first of its new rows, and its
 *  K and V planes. */
typedef struct {
    nk_size_t segment, key_value_head, slot_positions, length, rows, first_row;
    nk_byte_t *keys_plane, *values_plane;
} nk_attention_append_task_t;

/** Locates task @p task_idx of an append to @p key_value_packed, whose planes hold slots rounded
 *  up to @p position_multiple positions of @p unit_bytes. New rows lie segment after segment, so
 *  @p first_row steps past the counts of the segments from @p row_segment up to the task's own. */
NUMKONG_INLINE nk_attention_append_task_t nk_attention_append_task_serial_(
    void *key_value_packed, nk_u32_t const *append_counts, nk_size_t task_idx, nk_size_t position_multiple,
    nk_size_t unit_bytes, nk_size_t *row_segment, nk_size_t *first_row) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_attention_append_task_t task;
    task.segment = task_idx / key_value_head_count, task.key_value_head = task_idx % key_value_head_count;
    for (; *row_segment < task.segment; ++*row_segment) *first_row += append_counts[*row_segment];
    task.first_row = *first_row;
    task.slot_positions = nk_attention_pack_slot_serial_(key_offsets, task.segment);
    task.length = key_lengths[task.segment];
    nk_size_t const count = append_counts[task.segment], spare = task.slot_positions - task.length;
    task.rows = count < spare ? count : spare;
    nk_size_t const plane_bytes = nk_size_round_up_to_multiple_(task.slot_positions, position_multiple) * unit_bytes;
    task.keys_plane = (nk_byte_t *)key_value_packed + sizeof(*header) +
                      nk_attention_pack_directory_size_(segment_count) +
                      nk_attention_packed_payload_offsets_(key_value_packed)[task.segment] +
                      task.key_value_head * plane_bytes;
    task.values_plane = task.keys_plane + key_value_head_count * plane_bytes;
    return task;
}

/** Ends @p task: with the segment's last K/V head, advances its stored length by the rows written
 *  and sets the header's @c overflowed word when the slot clipped @p append_counts. */
NUMKONG_INLINE void nk_attention_append_advance_serial_(void *key_value_packed, nk_u32_t const *append_counts,
                                                        nk_attention_append_task_t const *task) {
    nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)key_value_packed;
    if (task->key_value_head + 1 != header->key_value_head_count) return;
    nk_u32_t *key_lengths = (nk_u32_t *)nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    key_lengths[task->segment] = (nk_u32_t)(task->length + task->rows);
    if (task->rows != append_counts[task->segment]) header->overflowed = 1;
}

/** Whether an append's shape matches the pack's header, the pack came from @p capability, and its
 *  window holds whole segments, so each segment's last head advances its length once the other
 *  heads have written. */
NUMKONG_INLINE nk_status_t nk_attention_append_validate_(void const *key_value_packed, nk_size_t key_value_head_count,
                                                         nk_size_t depth, nk_size_t segment_count,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end,
                                                         nk_capability_t capability) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    if (header->capability != capability) return nk_pack_mismatch_k;
    if (header->key_value_head_count != key_value_head_count || header->depth != depth ||
        header->segments != segment_count || key_value_head_count == 0)
        return nk_unexpected_dimensions_k;
    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if ((tasks_begin < total_tasks && tasks_begin % key_value_head_count != 0) ||
        (tasks_end < total_tasks && tasks_end % key_value_head_count != 0))
        return nk_unexpected_dimensions_k;
    return nk_success_k;
}

/**
 *  @brief Reads a packed KV cache's shape and flags from @p header, the pack's own header or a
 *      host copy of it, and locates the slot boundaries and key counts in @p key_value_packed.
 *
 *  Shared by every per-(dtype, ISA) shape accessor. The locators are address arithmetic, so they
 *  point into whichever memory holds the pack. Returns @c nk_unexpected_dimensions_k once any
 *  append since the pack clipped rows at a full slot, @c nk_pack_mismatch_k once any append since
 *  the pack left out NVFP4 rows under other tensor scales, and @c nk_success_k otherwise, writing
 *  every output in each case.
 */
NUMKONG_INLINE nk_status_t nk_attention_packed_shape_(void const *header, void const *key_value_packed,
                                                      nk_size_t *key_value_head_count, nk_size_t *depth,
                                                      nk_size_t *segments, nk_u32_t const **key_offsets,
                                                      nk_u32_t const **key_lengths) {
    nk_attention_packed_header_t const *fields = (nk_attention_packed_header_t const *)header;
    *key_value_head_count = fields->key_value_head_count;
    *depth = fields->depth;
    *segments = fields->segments;
    *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, fields->segments);
    *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, fields->segments);
    if (fields->overflowed) return nk_unexpected_dimensions_k;
    return fields->mismatched ? nk_pack_mismatch_k : nk_success_k;
}

/** Whether one capability among @p capability packed @p key_value_packed: @c nk_cap_cpus_k for the
 *  directory every CPU capability shares, the exact capability for the payload. */
NUMKONG_INLINE int nk_attention_packed_by_(void const *key_value_packed, nk_capability_t capability) {
    nk_capability_t const producer = ((nk_attention_packed_header_t const *)key_value_packed)->capability;
    return (producer & capability) && !(producer & (producer - 1));
}

/** Checks a CPU pack against @p capability and the call's heads, depth and query rows, reading the
 *  segment count from the pack. */
NUMKONG_INLINE nk_status_t nk_attention_packed_validate_(void const *key_value_packed, nk_capability_t capability,
                                                         nk_size_t head_count, nk_size_t key_value_head_count,
                                                         nk_size_t depth, nk_u32_t const *query_offsets,
                                                         nk_size_t query_token_count) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    if (header->capability != capability) return nk_pack_mismatch_k;
    if (!key_value_head_count || !head_count || head_count % key_value_head_count ||
        header->key_value_head_count != key_value_head_count || header->depth != depth ||
        query_offsets[header->segments] != query_token_count)
        return nk_unexpected_dimensions_k;
    for (nk_size_t i = 0; i < header->segments; ++i)
        if (query_offsets[i] > query_offsets[i + 1]) return nk_unexpected_dimensions_k;
    return nk_success_k;
}

/** The position of a segment's first query row: queries align to the end of the @p key_count keys,
 *  so the first of @p query_count rows sits at @p key_count − @p query_count, which lies before
 *  key 0 when that is negative. */
NUMKONG_INLINE nk_i64_t nk_attention_first_position_serial_(nk_size_t query_count,
                                                            nk_size_t key_count) NUMKONG_STREAMABLE_ {
    return (nk_i64_t)key_count - (nk_i64_t)query_count;
}

/** The segment holding query token @p token: the last of @p segment_count whose first row in
 *  @p query_offsets is at most @p token, so empty segments before it are skipped. */
NUMKONG_CONSTEXPR nk_size_t nk_attention_segment_of_serial_(nk_u32_t const *query_offsets, nk_size_t segment_count,
                                                            nk_size_t token) NUMKONG_STREAMABLE_ {
    nk_size_t low = 0, high = segment_count;
    while (high - low > 1) {
        nk_size_t const middle = low + (high - low) / 2;
        if (query_offsets[middle] <= token) low = middle;
        else high = middle;
    }
    return low;
}

/** The natural log-sum-exp of a row whose base-2 scores peak at @p max2, given @p sum of their
 *  2^(score₂ − @p max2) weights: −∞ for a row that saw no key, NaN for a row a NaN reached. */
NUMKONG_INLINE nk_f32_t nk_attention_log_sum_exp_serial_(nk_f32_t max2, nk_f32_t sum) NUMKONG_STREAMABLE_ {
    return sum > 0 ? max2 * NUMKONG_F32_LN2_ + nk_f32_log_serial_(sum) : sum == 0 ? -NUMKONG_F32_INF : sum;
}

/** Rounds @p weight to BF16, as BF16 and MX attention read their softmax weights. */
NUMKONG_INLINE nk_f32_t nk_attention_bf16_weight_serial_(nk_f32_t weight) {
    nk_bf16_t narrow;
    nk_f32_t rounded;
    nk_f32_to_bf16_serial_(&weight, &narrow), nk_bf16_to_f32_serial_(&narrow, &rounded);
    return rounded;
}

/** Rounds @p weight to F16, as F16, E4M3 and NVFP4 attention read their softmax weights. */
NUMKONG_INLINE nk_f32_t nk_attention_f16_weight_serial_(nk_f32_t weight) {
    nk_f16_t narrow;
    nk_f32_t rounded;
    nk_f32_to_f16_serial_(&weight, &narrow), nk_f16_to_f32_serial_(&narrow, &rounded);
    return rounded;
}

NUMKONG_INLINE nk_f32_t nk_attention_load_bf16_serial_(void const *element) {
    nk_f32_t result;
    nk_bf16_to_f32_serial_((nk_bf16_t const *)element, &result);
    return result;
}

NUMKONG_INLINE nk_f32_t nk_attention_load_f16_serial_(void const *element) {
    nk_f32_t result;
    nk_f16_to_f32_serial_((nk_f16_t const *)element, &result);
    return result;
}

NUMKONG_INLINE nk_f32_t nk_attention_load_e4m3_serial_(void const *element) {
    nk_f32_t result;
    nk_e4m3_to_f32_serial_((nk_e4m3_t const *)element, &result);
    return result;
}

enum {

    /** Widest span of block exponents an MX plane rebases across into F32: rebased E5M2 elements
     *  then lie within 2⁻⁷⁴ … 2⁴⁷, so their products with any query code stay normal and exact. */
    nk_attention_plane_window_k = 89,

    /** The plane-exponent entry of an MX plane kept as raw codes and scale codes. */
    nk_attention_raw_plane_k = -128,
};

/** Bytes of an MX pack's plane-exponent table, 64-byte padded: one entry per K plane and per V
 *  plane, each segment's K planes first. */
NUMKONG_INLINE nk_size_t nk_attention_plane_exponents_size_serial_(nk_size_t key_value_head_count,
                                                                   nk_size_t segment_count) NUMKONG_STREAMABLE_ {
    return nk_size_round_up_to_multiple_(2 * key_value_head_count * segment_count, 64);
}

/** Where an MX pack's plane-exponent table starts: at the bound of its planes, padded to
 *  @p position_multiple positions of @p unit_bytes, over the slots of @p key_offsets, past the
 *  slack the directory zeroes. */
NUMKONG_INLINE nk_size_t nk_attention_plane_exponents_offset_serial_(nk_size_t key_value_head_count,
                                                                     nk_size_t position_multiple, nk_size_t unit_bytes,
                                                                     nk_u32_t const *key_offsets,
                                                                     nk_size_t segment_count) NUMKONG_STREAMABLE_ {
    return nk_attention_pack_bound_(key_value_head_count, key_offsets[segment_count] - key_offsets[0], segment_count,
                                    position_multiple, unit_bytes);
}

/** The plane-exponent entry of @p rows rows of @p blocks UE8M0 scale codes, @p stride bytes apart:
 *  their largest finite exponent, 0 when none is, or @c nk_attention_raw_plane_k when any is NaN or
 *  they span more than @c nk_attention_plane_window_k binades. */
NUMKONG_INLINE nk_i8_t nk_attention_plane_exponent_ue8m0_(nk_u8_t const *scales, nk_size_t stride, nk_size_t rows,
                                                          nk_size_t blocks) NUMKONG_STREAMABLE_ {
    nk_i32_t low = 255, high = 0;
    for (nk_size_t row = 0; row < rows; row++)
        for (nk_size_t block = 0; block < blocks; block++) {
            nk_i32_t const code = scales[row * stride + block];
            if (code == 255) return nk_attention_raw_plane_k;
            if (code == 0) continue;
            low = code < low ? code : low, high = code > high ? code : high;
        }
    if (low > high) return 0;
    return (nk_i8_t)(high - low > nk_attention_plane_window_k ? nk_attention_raw_plane_k : high - 127);
}

/** The power of two an MX plane's F32 values sit under: its entry less 31, or 0 for raw planes. */
NUMKONG_INLINE nk_i32_t nk_attention_plane_base_serial_(nk_i8_t exponent) NUMKONG_STREAMABLE_ {
    return exponent == nk_attention_raw_plane_k ? 0 : exponent - nk_cross_scaled_headroom_k;
}

/** Bytes of an MX pack's source rows over @p token_count slot positions: per K and V plane, the
 *  @p codes_bytes of each row's codes, then the @p blocks of each row's scale codes. */
NUMKONG_INLINE nk_size_t nk_attention_plane_sources_size_serial_(nk_size_t key_value_head_count, nk_size_t token_count,
                                                                 nk_size_t codes_bytes,
                                                                 nk_size_t blocks) NUMKONG_STREAMABLE_ {
    return 2 * key_value_head_count * token_count * (codes_bytes + blocks);
}

/** The source codes of plane @p plane_index of segment @p segment_idx in an MX pack whose source
 *  rows start at @p sources_offset: K planes first, each its slot of codes rows, then its slot of
 *  scale rows, segments after one another as their slots are. */
NUMKONG_INLINE nk_u8_t *nk_attention_plane_sources_serial_(void *key_value_packed, nk_size_t sources_offset,
                                                           nk_size_t key_value_head_count, nk_u32_t const *key_offsets,
                                                           nk_size_t segment_idx, nk_size_t plane_index,
                                                           nk_size_t codes_bytes, nk_size_t blocks) {
    nk_size_t const rows_before = 2 * key_value_head_count * (key_offsets[segment_idx] - key_offsets[0]) +
                                  plane_index * nk_attention_pack_slot_serial_(key_offsets, segment_idx);
    return (nk_u8_t *)key_value_packed + sources_offset + rows_before * (codes_bytes + blocks);
}

/** Copies @p rows source rows into slot rows @p begin onward of a plane's sources, taking
 *  @p codes_bytes of codes from @p codes and @p blocks scale codes from @p scales per row, with
 *  rows @p stride and <tt>stride · blocks / codes_bytes</tt> bytes apart. Returns the plane's exponent
 *  entry over its first <tt>begin + rows</tt> rows. */
NUMKONG_INLINE nk_i8_t nk_attention_plane_sources_copy_serial_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                               nk_size_t stride, nk_size_t begin, nk_size_t rows,
                                                               nk_size_t slot_positions, nk_size_t codes_bytes,
                                                               nk_size_t blocks, nk_u8_t *sources) {
    nk_size_t const scales_stride = stride * blocks / codes_bytes;
    nk_u8_t *source_scales = sources + slot_positions * codes_bytes;
    for (nk_size_t row = 0; row < rows; row++) {
        for (nk_size_t byte = 0; byte < codes_bytes; byte++)
            sources[(begin + row) * codes_bytes + byte] = codes[row * stride + byte];
        for (nk_size_t block = 0; block < blocks; block++)
            source_scales[(begin + row) * blocks + block] = scales[row * scales_stride + block];
    }
    return nk_attention_plane_exponent_ue8m0_(source_scales, blocks, begin + rows, blocks);
}

/** Fills a @p row_bytes long row of a raw plane with @p codes_bytes of @p codes, then @p blocks
 *  scale codes, then zeros. */
NUMKONG_INLINE void nk_attention_raw_row_serial_(nk_u8_t const *codes, nk_size_t codes_bytes, nk_u8_t const *scales,
                                                 nk_size_t blocks, nk_size_t row_bytes, void *row) {
    nk_u8_t *bytes = (nk_u8_t *)row;
    for (nk_size_t byte = 0; byte < row_bytes; byte++)
        bytes[byte] = byte < codes_bytes ? codes[byte] : byte < codes_bytes + blocks ? scales[byte - codes_bytes] : 0;
}

/** Copies @p rows MX rows into a plane as cached: each row's @p codes_bytes of @p codes, then its
 *  @p blocks UE8M0 scale codes, with source rows of codes @p stride bytes apart and rows of scale
 *  codes <tt>stride · blocks / codes_bytes</tt>. */
NUMKONG_INLINE void nk_attention_cache_rows_serial_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t stride,
                                                    nk_size_t rows, nk_size_t codes_bytes, nk_size_t blocks,
                                                    nk_u8_t *plane) {
    nk_size_t const scales_stride = stride * blocks / codes_bytes;
    for (nk_size_t row = 0; row < rows; row++)
        nk_attention_raw_row_serial_(codes + row * stride, codes_bytes, scales + row * scales_stride, blocks,
                                     codes_bytes + blocks, plane + row * (codes_bytes + blocks));
}

/** The UE8M0 scale @p code of a cached MX row over 2 to the power of its plane's @p base, as F32:
 *  exact inside the plane window, zero for 0 and NaN for 0xFF. */
NUMKONG_INLINE nk_f32_t nk_attention_rebased_scale_serial_(nk_u8_t code, nk_i32_t base) {
    nk_ue8m0_t const rebased = code == 0 || code == 0xFF ? code : (nk_u8_t)(code - base);
    nk_f32_t scale;
    nk_ue8m0_to_f32_serial_(&rebased, &scale);
    return scale;
}

/** Element @p index of an NVFP4 row of @p codes times its UE4M3 block scale, exactly. */
NUMKONG_INLINE nk_f32_t nk_attention_load_nvfp4_serial_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t index) {
    nk_i32_t exponent;
    return nk_e2m1_load_f32_serial_(codes, index) * nk_ue4m3_split_serial_(scales[index / 16], &exponent);
}

/** Element @p index of an MXFP4 row of @p codes times its block scale, rebased by @p base. */
NUMKONG_INLINE nk_f32_t nk_attention_load_mxfp4_serial_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t index,
                                                        nk_i32_t base) {
    nk_i32_t exponent;
    nk_f32_t const mantissa = nk_ue8m0_split_serial_(scales[index / 32], &exponent);
    return nk_scale_f32_serial_(nk_e2m1_load_f32_serial_(codes, index) * mantissa, exponent - base);
}

/** Element @p index of a cached MXFP4 row of @p depth elements, its codes then its UE8M0 scale
 *  codes, in a plane at @p exponent, under the plane's base: the element times its rebased scale,
 *  exact inside the plane window, or the raw decode of a plane past it. */
NUMKONG_INLINE nk_f32_t nk_attention_plane_mxfp4_serial_(nk_u8_t const *row, nk_i8_t exponent, nk_size_t depth,
                                                         nk_size_t index) {
    if (exponent == nk_attention_raw_plane_k) return nk_attention_load_mxfp4_serial_(row, row + depth / 2, index, 0);
    return nk_e2m1_load_f32_serial_(row, index) *
           nk_attention_rebased_scale_serial_(row[depth / 2 + index / 32], nk_attention_plane_base_serial_(exponent));
}

/** The base-2 score of an MXFP4 query row against a packed key row in a plane at @p exponent:
 *  F32 sums per query block, each added at its exponent plus the plane's base into a wide sum, or
 *  the exact dot of raw codes on both sides for a raw plane, rounded once times @p scale2. */
NUMKONG_INLINE nk_f32_t nk_attention_score_mxfp4_serial_(nk_u8_t const *query_row, nk_u8_t const *query_scales,
                                                         nk_u8_t const *key_row, nk_i8_t exponent, nk_size_t depth,
                                                         nk_f32_t scale2) {
    nk_cross_wide_sum_t dot = {0, 0};
    if (exponent == nk_attention_raw_plane_k) {
        nk_cross_wide_sum_t query_sumsq, key_sumsq;
        dot = nk_cross_scaled_exact_wide_mxfp4_serial_(query_row, query_scales, key_row, key_row + depth / 2, depth,
                                                       &query_sumsq, &key_sumsq);
    }
    else
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_i32_t query_exponent;
            nk_f32_t const mantissa = nk_ue8m0_split_serial_(query_scales[block], &query_exponent);
            nk_f32_t block_sum = 0;
            for (nk_size_t index = block * 32; index != (block + 1) * 32; index++)
                block_sum += nk_e2m1_load_f32_serial_(query_row, index) *
                             nk_attention_plane_mxfp4_serial_(key_row, exponent, depth, index);
            nk_cross_wide_add_serial_(&dot, block_sum * mantissa,
                                      query_exponent + exponent - nk_cross_scaled_headroom_k);
        }
    return nk_scale_f32_serial_(dot.sum * scale2, dot.exponent);
}

/** Element @p index of an MXFP6 E2M3 row of @p codes times its block scale, rebased by @p base. */
NUMKONG_INLINE nk_f32_t nk_attention_load_mxfp6e2m3_serial_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t index, nk_i32_t base) {
    nk_i32_t exponent;
    nk_f32_t const mantissa = nk_ue8m0_split_serial_(scales[index / 32], &exponent);
    return nk_scale_f32_serial_(nk_e2m3_load_f32_serial_(codes, index) * mantissa, exponent - base);
}

/** Element @p index of a cached MXFP6 E2M3 row of @p depth elements, its codes then its UE8M0 scale
 *  codes, in a plane at @p exponent, under the plane's base: the element times its rebased scale,
 *  exact inside the plane window, or the raw decode of a plane past it. */
NUMKONG_INLINE nk_f32_t nk_attention_plane_mxfp6e2m3_serial_(nk_u8_t const *row, nk_i8_t exponent, nk_size_t depth,
                                                             nk_size_t index) {
    if (exponent == nk_attention_raw_plane_k) return nk_attention_load_mxfp6e2m3_serial_(row, row + depth, index, 0);
    return nk_e2m3_load_f32_serial_(row, index) *
           nk_attention_rebased_scale_serial_(row[depth + index / 32], nk_attention_plane_base_serial_(exponent));
}

/** @c nk_attention_score_mxfp4_serial_ for MXFP6 E2M3. */
NUMKONG_INLINE nk_f32_t nk_attention_score_mxfp6e2m3_serial_(nk_u8_t const *query_row, nk_u8_t const *query_scales,
                                                             nk_u8_t const *key_row, nk_i8_t exponent, nk_size_t depth,
                                                             nk_f32_t scale2) {
    nk_cross_wide_sum_t dot = {0, 0};
    if (exponent == nk_attention_raw_plane_k) {
        nk_cross_wide_sum_t query_sumsq, key_sumsq;
        dot = nk_cross_scaled_exact_wide_mxfp6e2m3_serial_(query_row, query_scales, key_row, key_row + depth, depth,
                                                           &query_sumsq, &key_sumsq);
    }
    else
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_i32_t query_exponent;
            nk_f32_t const mantissa = nk_ue8m0_split_serial_(query_scales[block], &query_exponent);
            nk_f32_t block_sum = 0;
            for (nk_size_t index = block * 32; index != (block + 1) * 32; index++)
                block_sum += nk_e2m3_load_f32_serial_(query_row, index) *
                             nk_attention_plane_mxfp6e2m3_serial_(key_row, exponent, depth, index);
            nk_cross_wide_add_serial_(&dot, block_sum * mantissa,
                                      query_exponent + exponent - nk_cross_scaled_headroom_k);
        }
    return nk_scale_f32_serial_(dot.sum * scale2, dot.exponent);
}

/** Element @p index of an MXFP6 E3M2 row of @p codes times its block scale, rebased by @p base. */
NUMKONG_INLINE nk_f32_t nk_attention_load_mxfp6e3m2_serial_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t index, nk_i32_t base) {
    nk_i32_t exponent;
    nk_f32_t const mantissa = nk_ue8m0_split_serial_(scales[index / 32], &exponent);
    return nk_scale_f32_serial_(nk_e3m2_load_f32_serial_(codes, index) * mantissa, exponent - base);
}

/** Element @p index of a cached MXFP6 E3M2 row of @p depth elements, its codes then its UE8M0 scale
 *  codes, in a plane at @p exponent, under the plane's base: the element times its rebased scale,
 *  exact inside the plane window, or the raw decode of a plane past it. */
NUMKONG_INLINE nk_f32_t nk_attention_plane_mxfp6e3m2_serial_(nk_u8_t const *row, nk_i8_t exponent, nk_size_t depth,
                                                             nk_size_t index) {
    if (exponent == nk_attention_raw_plane_k) return nk_attention_load_mxfp6e3m2_serial_(row, row + depth, index, 0);
    return nk_e3m2_load_f32_serial_(row, index) *
           nk_attention_rebased_scale_serial_(row[depth + index / 32], nk_attention_plane_base_serial_(exponent));
}

/** @c nk_attention_score_mxfp4_serial_ for MXFP6 E3M2. */
NUMKONG_INLINE nk_f32_t nk_attention_score_mxfp6e3m2_serial_(nk_u8_t const *query_row, nk_u8_t const *query_scales,
                                                             nk_u8_t const *key_row, nk_i8_t exponent, nk_size_t depth,
                                                             nk_f32_t scale2) {
    nk_cross_wide_sum_t dot = {0, 0};
    if (exponent == nk_attention_raw_plane_k) {
        nk_cross_wide_sum_t query_sumsq, key_sumsq;
        dot = nk_cross_scaled_exact_wide_mxfp6e3m2_serial_(query_row, query_scales, key_row, key_row + depth, depth,
                                                           &query_sumsq, &key_sumsq);
    }
    else
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_i32_t query_exponent;
            nk_f32_t const mantissa = nk_ue8m0_split_serial_(query_scales[block], &query_exponent);
            nk_f32_t block_sum = 0;
            for (nk_size_t index = block * 32; index != (block + 1) * 32; index++)
                block_sum += nk_e3m2_load_f32_serial_(query_row, index) *
                             nk_attention_plane_mxfp6e3m2_serial_(key_row, exponent, depth, index);
            nk_cross_wide_add_serial_(&dot, block_sum * mantissa,
                                      query_exponent + exponent - nk_cross_scaled_headroom_k);
        }
    return nk_scale_f32_serial_(dot.sum * scale2, dot.exponent);
}

/** Element @p index of an MXFP8 E4M3 row of @p codes times its block scale, rebased by @p base. */
NUMKONG_INLINE nk_f32_t nk_attention_load_mxfp8e4m3_serial_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t index, nk_i32_t base) {
    nk_i32_t exponent;
    nk_f32_t const mantissa = nk_ue8m0_split_serial_(scales[index / 32], &exponent);
    return nk_scale_f32_serial_(nk_e4m3_load_f32_serial_(codes, index) * mantissa, exponent - base);
}

/** Element @p index of a cached MXFP8 E4M3 row of @p depth elements, its codes then its UE8M0 scale
 *  codes, in a plane at @p exponent, under the plane's base: the element times its rebased scale,
 *  exact inside the plane window, or the raw decode of a plane past it. */
NUMKONG_INLINE nk_f32_t nk_attention_plane_mxfp8e4m3_serial_(nk_u8_t const *row, nk_i8_t exponent, nk_size_t depth,
                                                             nk_size_t index) {
    if (exponent == nk_attention_raw_plane_k) return nk_attention_load_mxfp8e4m3_serial_(row, row + depth, index, 0);
    return nk_e4m3_load_f32_serial_(row, index) *
           nk_attention_rebased_scale_serial_(row[depth + index / 32], nk_attention_plane_base_serial_(exponent));
}

/** @c nk_attention_score_mxfp4_serial_ for MXFP8 E4M3. */
NUMKONG_INLINE nk_f32_t nk_attention_score_mxfp8e4m3_serial_(nk_u8_t const *query_row, nk_u8_t const *query_scales,
                                                             nk_u8_t const *key_row, nk_i8_t exponent, nk_size_t depth,
                                                             nk_f32_t scale2) {
    nk_cross_wide_sum_t dot = {0, 0};
    if (exponent == nk_attention_raw_plane_k) {
        nk_cross_wide_sum_t query_sumsq, key_sumsq;
        dot = nk_cross_scaled_exact_wide_mxfp8e4m3_serial_(query_row, query_scales, key_row, key_row + depth, depth,
                                                           &query_sumsq, &key_sumsq);
    }
    else
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_i32_t query_exponent;
            nk_f32_t const mantissa = nk_ue8m0_split_serial_(query_scales[block], &query_exponent);
            nk_f32_t block_sum = 0;
            for (nk_size_t index = block * 32; index != (block + 1) * 32; index++)
                block_sum += nk_e4m3_load_f32_serial_(query_row, index) *
                             nk_attention_plane_mxfp8e4m3_serial_(key_row, exponent, depth, index);
            nk_cross_wide_add_serial_(&dot, block_sum * mantissa,
                                      query_exponent + exponent - nk_cross_scaled_headroom_k);
        }
    return nk_scale_f32_serial_(dot.sum * scale2, dot.exponent);
}

/** Element @p index of an MXFP8 E5M2 row of @p codes times its block scale, rebased by @p base. */
NUMKONG_INLINE nk_f32_t nk_attention_load_mxfp8e5m2_serial_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                            nk_size_t index, nk_i32_t base) {
    nk_i32_t exponent;
    nk_f32_t const mantissa = nk_ue8m0_split_serial_(scales[index / 32], &exponent);
    return nk_scale_f32_serial_(nk_e5m2_load_f32_serial_(codes, index) * mantissa, exponent - base);
}

/** Element @p index of a cached MXFP8 E5M2 row of @p depth elements, its codes then its UE8M0 scale
 *  codes, in a plane at @p exponent, under the plane's base: the element times its rebased scale,
 *  exact inside the plane window, or the raw decode of a plane past it. */
NUMKONG_INLINE nk_f32_t nk_attention_plane_mxfp8e5m2_serial_(nk_u8_t const *row, nk_i8_t exponent, nk_size_t depth,
                                                             nk_size_t index) {
    if (exponent == nk_attention_raw_plane_k) return nk_attention_load_mxfp8e5m2_serial_(row, row + depth, index, 0);
    return nk_e5m2_load_f32_serial_(row, index) *
           nk_attention_rebased_scale_serial_(row[depth + index / 32], nk_attention_plane_base_serial_(exponent));
}

/** @c nk_attention_score_mxfp4_serial_ for MXFP8 E5M2. */
NUMKONG_INLINE nk_f32_t nk_attention_score_mxfp8e5m2_serial_(nk_u8_t const *query_row, nk_u8_t const *query_scales,
                                                             nk_u8_t const *key_row, nk_i8_t exponent, nk_size_t depth,
                                                             nk_f32_t scale2) {
    nk_cross_wide_sum_t dot = {0, 0};
    if (exponent == nk_attention_raw_plane_k) {
        nk_cross_wide_sum_t query_sumsq, key_sumsq;
        dot = nk_cross_scaled_exact_wide_mxfp8e5m2_serial_(query_row, query_scales, key_row, key_row + depth, depth,
                                                           &query_sumsq, &key_sumsq);
    }
    else
        for (nk_size_t block = 0; block * 32 < depth; block++) {
            nk_i32_t query_exponent;
            nk_f32_t const mantissa = nk_ue8m0_split_serial_(query_scales[block], &query_exponent);
            nk_f32_t block_sum = 0;
            for (nk_size_t index = block * 32; index != (block + 1) * 32; index++)
                block_sum += nk_e5m2_load_f32_serial_(query_row, index) *
                             nk_attention_plane_mxfp8e5m2_serial_(key_row, exponent, depth, index);
            nk_cross_wide_add_serial_(&dot, block_sum * mantissa,
                                      query_exponent + exponent - nk_cross_scaled_headroom_k);
        }
    return nk_scale_f32_serial_(dot.sum * scale2, dot.exponent);
}

/** Widens @p positions BF16 rows of K/V head @p key_value_head_idx, from row @p first_position of
 *  @p keys and @p values, into consecutive rows of F32 planes. */
NUMKONG_INLINE void nk_attention_pack_rows_bf16_serial_(nk_bf16_t const *keys, nk_size_t key_stride,
                                                        nk_bf16_t const *values, nk_size_t value_stride,
                                                        nk_size_t first_position, nk_size_t positions,
                                                        nk_size_t key_value_head_idx, nk_size_t depth,
                                                        nk_f32_t *keys_plane, nk_f32_t *values_plane) {
    for (nk_size_t position_idx = 0; position_idx < positions; position_idx++) {
        nk_byte_t const *keys_row = (nk_byte_t const *)keys + (first_position + position_idx) * key_stride +
                                    key_value_head_idx * depth * sizeof(nk_bf16_t);
        nk_byte_t const *values_row = (nk_byte_t const *)values + (first_position + position_idx) * value_stride +
                                      key_value_head_idx * depth * sizeof(nk_bf16_t);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            keys_plane[position_idx * depth + channel_idx] = nk_attention_load_bf16_serial_(
                keys_row + channel_idx * sizeof(nk_bf16_t));
            values_plane[position_idx * depth + channel_idx] = nk_attention_load_bf16_serial_(
                values_row + channel_idx * sizeof(nk_bf16_t));
        }
    }
}

/** @c nk_attention_pack_rows_bf16_serial_ for F16. */
NUMKONG_INLINE void nk_attention_pack_rows_f16_serial_(nk_f16_t const *keys, nk_size_t key_stride,
                                                       nk_f16_t const *values, nk_size_t value_stride,
                                                       nk_size_t first_position, nk_size_t positions,
                                                       nk_size_t key_value_head_idx, nk_size_t depth,
                                                       nk_f32_t *keys_plane, nk_f32_t *values_plane) {
    for (nk_size_t position_idx = 0; position_idx < positions; position_idx++) {
        nk_byte_t const *keys_row = (nk_byte_t const *)keys + (first_position + position_idx) * key_stride +
                                    key_value_head_idx * depth * sizeof(nk_f16_t);
        nk_byte_t const *values_row = (nk_byte_t const *)values + (first_position + position_idx) * value_stride +
                                      key_value_head_idx * depth * sizeof(nk_f16_t);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            keys_plane[position_idx * depth + channel_idx] = nk_attention_load_f16_serial_(
                keys_row + channel_idx * sizeof(nk_f16_t));
            values_plane[position_idx * depth + channel_idx] = nk_attention_load_f16_serial_(
                values_row + channel_idx * sizeof(nk_f16_t));
        }
    }
}

/** @c nk_attention_pack_rows_bf16_serial_ for E4M3. */
NUMKONG_INLINE void nk_attention_pack_rows_e4m3_serial_(nk_e4m3_t const *keys, nk_size_t key_stride,
                                                        nk_e4m3_t const *values, nk_size_t value_stride,
                                                        nk_size_t first_position, nk_size_t positions,
                                                        nk_size_t key_value_head_idx, nk_size_t depth,
                                                        nk_f32_t *keys_plane, nk_f32_t *values_plane) {
    for (nk_size_t position_idx = 0; position_idx < positions; position_idx++) {
        nk_byte_t const *keys_row = (nk_byte_t const *)keys + (first_position + position_idx) * key_stride +
                                    key_value_head_idx * depth * sizeof(nk_e4m3_t);
        nk_byte_t const *values_row = (nk_byte_t const *)values + (first_position + position_idx) * value_stride +
                                      key_value_head_idx * depth * sizeof(nk_e4m3_t);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            keys_plane[position_idx * depth + channel_idx] = nk_attention_load_e4m3_serial_(
                keys_row + channel_idx * sizeof(nk_e4m3_t));
            values_plane[position_idx * depth + channel_idx] = nk_attention_load_e4m3_serial_(
                values_row + channel_idx * sizeof(nk_e4m3_t));
        }
    }
}

/** Copies @p positions I8 rows of K/V head @p key_value_head_idx, from row @p first_position of
 *  @p keys and @p values, into consecutive rows of I8 planes. */
NUMKONG_INLINE void nk_attention_pack_rows_i8_serial_(nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                      nk_size_t value_stride, nk_size_t first_position,
                                                      nk_size_t positions, nk_size_t key_value_head_idx,
                                                      nk_size_t depth, nk_i8_t *keys_plane, nk_i8_t *values_plane) {
    for (nk_size_t position_idx = 0; position_idx < positions; position_idx++) {
        nk_i8_t const *keys_row = (nk_i8_t const *)((nk_byte_t const *)keys +
                                                    (first_position + position_idx) * key_stride) +
                                  key_value_head_idx * depth;
        nk_i8_t const *values_row = (nk_i8_t const *)((nk_byte_t const *)values +
                                                      (first_position + position_idx) * value_stride) +
                                    key_value_head_idx * depth;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            keys_plane[position_idx * depth + channel_idx] = keys_row[channel_idx];
            values_plane[position_idx * depth + channel_idx] = values_row[channel_idx];
        }
    }
}

/** Writes @p positions NVFP4 rows of K/V head @p key_value_head_idx, from row @p first_position of
 *  @p keys and @p values, as their E2M1 codes, then their UE4M3 block scales. */
NUMKONG_INLINE void nk_attention_pack_rows_nvfp4_serial_(nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                         nk_size_t first_position, nk_size_t positions,
                                                         nk_size_t key_value_head_idx, nk_size_t depth,
                                                         nk_u8_t *keys_plane, nk_u8_t *values_plane) {
    nk_size_t const key_scales_stride = key_stride / 8, value_scales_stride = value_stride / 8;
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 16, row_bytes = codes_bytes + blocks;
    for (nk_size_t position_idx = 0; position_idx < positions; position_idx++) {
        nk_size_t const position = first_position + position_idx;
        nk_u8_t const *keys_row = (nk_u8_t const *)keys->elements + position * key_stride +
                                  key_value_head_idx * depth / 2;
        nk_u8_t const *values_row = (nk_u8_t const *)values->elements + position * value_stride +
                                    key_value_head_idx * depth / 2;
        nk_u8_t const *key_scales = (nk_u8_t const *)keys->scales + position * key_scales_stride +
                                    key_value_head_idx * depth / 16;
        nk_u8_t const *value_scales = (nk_u8_t const *)values->scales + position * value_scales_stride +
                                      key_value_head_idx * depth / 16;
        nk_attention_raw_row_serial_(keys_row, codes_bytes, key_scales, blocks, row_bytes,
                                     keys_plane + position_idx * row_bytes);
        nk_attention_raw_row_serial_(values_row, codes_bytes, value_scales, blocks, row_bytes,
                                     values_plane + position_idx * row_bytes);
    }
}

/** BF16 packing core: widen K and V rows to F32 planes <tt>[key_value_head][slot position][channel]</tt>,
 *  zero each plane past the segment's keys, and record the packing @p capability. */
NUMKONG_INLINE void nk_attention_pack_bf16_serial_(nk_bf16_t const *keys, nk_bf16_t const *values,
                                                   nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_size_t key_stride,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_capability_t capability) {

    nk_size_t const unit_bytes = depth * sizeof(nk_f32_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_f32_t *keys_plane = (nk_f32_t *)(payload_base + payload_offset) +
                               key_value_head_idx * slot_positions * depth;
        nk_f32_t *values_plane = keys_plane + key_value_head_count * slot_positions * depth;
        nk_attention_pack_rows_bf16_serial_(keys, key_stride, values, value_stride, key_offsets[segment_idx],
                                            position_count, key_value_head_idx, depth, keys_plane, values_plane);
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, unit_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, unit_bytes);
    }
}

/** F16 packing core: widen K and V rows to F32 planes <tt>[key_value_head][slot position][channel]</tt>,
 *  zero each plane past the segment's keys, and record the packing @p capability. */
NUMKONG_INLINE void nk_attention_pack_f16_serial_(nk_f16_t const *keys, nk_f16_t const *values,
                                                  nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                                  void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_capability_t capability) {

    nk_size_t const unit_bytes = depth * sizeof(nk_f32_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_f32_t *keys_plane = (nk_f32_t *)(payload_base + payload_offset) +
                               key_value_head_idx * slot_positions * depth;
        nk_f32_t *values_plane = keys_plane + key_value_head_count * slot_positions * depth;
        nk_attention_pack_rows_f16_serial_(keys, key_stride, values, value_stride, key_offsets[segment_idx],
                                           position_count, key_value_head_idx, depth, keys_plane, values_plane);
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, unit_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, unit_bytes);
    }
}

/** E4M3 packing core: widen K and V rows to F32 planes <tt>[key_value_head][slot position][channel]</tt>,
 *  zero each plane past the segment's keys, and record the packing @p capability. */
NUMKONG_INLINE void nk_attention_pack_e4m3_serial_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                   nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_size_t key_stride,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_capability_t capability) {

    nk_size_t const unit_bytes = depth * sizeof(nk_f32_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_f32_t *keys_plane = (nk_f32_t *)(payload_base + payload_offset) +
                               key_value_head_idx * slot_positions * depth;
        nk_f32_t *values_plane = keys_plane + key_value_head_count * slot_positions * depth;
        nk_attention_pack_rows_e4m3_serial_(keys, key_stride, values, value_stride, key_offsets[segment_idx],
                                            position_count, key_value_head_idx, depth, keys_plane, values_plane);
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, unit_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, unit_bytes);
    }
}

/** I8 packing core: copy K and V rows into raw I8 planes
 *  <tt>[key_value_head][slot_position][channel]</tt>, zero each plane past the segment's keys, and
 *  record @p capability as the packing capability. */
NUMKONG_INLINE void nk_attention_pack_i8_serial_(nk_i8_t const *keys, nk_i8_t const *values,
                                                 nk_size_t key_value_head_count, nk_size_t depth,
                                                 nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                 nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,
                                                 void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                 nk_capability_t capability) {

    nk_size_t const unit_bytes = depth;
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_i8_t *keys_plane = (nk_i8_t *)(payload_base + payload_offset) + key_value_head_idx * slot_positions * depth;
        nk_i8_t *values_plane = keys_plane + key_value_head_count * slot_positions * depth;
        nk_attention_pack_rows_i8_serial_(keys, key_stride, values, value_stride, key_offsets[segment_idx],
                                          position_count, key_value_head_idx, depth, keys_plane, values_plane);
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, unit_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, unit_bytes);
    }
}

/** NVFP4 packing core: key and value planes of rows as stored, codes then block scales,
 *  zeroed past the segment's keys, and both tensor scales in the header, which the window
 *  from task 0 writes. */
NUMKONG_INLINE void nk_attention_pack_nvfp4_serial_(nk_nvfp4_cref_t const *keys, nk_nvfp4_cref_t const *values,
                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capability) {

    nk_size_t const unit_bytes = depth / 2 + depth / 16;
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_u8_t *keys_plane = (nk_u8_t *)(payload_base + payload_offset) +
                              key_value_head_idx * slot_positions * unit_bytes;
        nk_u8_t *values_plane = keys_plane + key_value_head_count * slot_positions * unit_bytes;
        nk_attention_pack_rows_nvfp4_serial_(keys, key_stride, values, value_stride, key_offsets[segment_idx],
                                             position_count, key_value_head_idx, depth, keys_plane, values_plane);
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions, unit_bytes);
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions, unit_bytes);
    }
}

/** MXFP4 packing core: each plane's rows as cached, codes then UE8M0 scale codes, zeroed past the
 *  segment's keys, its exponent entry over them, and the padding of the plane-exponent table, which
 *  the window from task 0 zeroes. */
NUMKONG_INLINE void nk_attention_pack_mxfp4_serial_(nk_mxfp4_cref_t const *keys, nk_mxfp4_cref_t const *values,
                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end,
                                                    nk_capability_t capability) {

    nk_size_t const codes_bytes = depth / 2, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp4_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)payload_base + payload_offset + plane_index * slot_positions * unit_bytes;
            nk_attention_cache_rows_serial_((nk_u8_t const *)operand->elements + key_offsets[segment_idx] * stride +
                                                key_value_head_idx * codes_bytes,
                                            (nk_u8_t const *)operand->scales +
                                                key_offsets[segment_idx] * (stride * blocks / codes_bytes) +
                                                key_value_head_idx * blocks,
                                            stride, position_count, codes_bytes, blocks, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, unit_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, position_count, blocks);
        }
    }
}

/** MXFP6 E2M3 packing core: each plane's rows as cached, codes then UE8M0 scale codes, zeroed
 *  past the segment's keys, its exponent entry over them, and the padding of the plane-exponent
 *  table, which the window from task 0 zeroes. */
NUMKONG_INLINE void nk_attention_pack_mxfp6e2m3_serial_(
    nk_mxfp6e2m3_cref_t const *keys, nk_mxfp6e2m3_cref_t const *values, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, nk_size_t key_stride,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
    nk_capability_t capability) {

    nk_size_t const codes_bytes = depth, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e2m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)payload_base + payload_offset + plane_index * slot_positions * unit_bytes;
            nk_attention_cache_rows_serial_((nk_u8_t const *)operand->elements + key_offsets[segment_idx] * stride +
                                                key_value_head_idx * codes_bytes,
                                            (nk_u8_t const *)operand->scales +
                                                key_offsets[segment_idx] * (stride * blocks / codes_bytes) +
                                                key_value_head_idx * blocks,
                                            stride, position_count, codes_bytes, blocks, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, unit_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, position_count, blocks);
        }
    }
}

/** MXFP6 E3M2 packing core: each plane's rows as cached, codes then UE8M0 scale codes, zeroed
 *  past the segment's keys, its exponent entry over them, and the padding of the plane-exponent
 *  table, which the window from task 0 zeroes. */
NUMKONG_INLINE void nk_attention_pack_mxfp6e3m2_serial_(
    nk_mxfp6e3m2_cref_t const *keys, nk_mxfp6e3m2_cref_t const *values, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, nk_size_t key_stride,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
    nk_capability_t capability) {

    nk_size_t const codes_bytes = depth, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e3m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)payload_base + payload_offset + plane_index * slot_positions * unit_bytes;
            nk_attention_cache_rows_serial_((nk_u8_t const *)operand->elements + key_offsets[segment_idx] * stride +
                                                key_value_head_idx * codes_bytes,
                                            (nk_u8_t const *)operand->scales +
                                                key_offsets[segment_idx] * (stride * blocks / codes_bytes) +
                                                key_value_head_idx * blocks,
                                            stride, position_count, codes_bytes, blocks, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, unit_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, position_count, blocks);
        }
    }
}

/** MXFP8 E4M3 packing core: each plane's rows as cached, codes then UE8M0 scale codes, zeroed
 *  past the segment's keys, its exponent entry over them, and the padding of the plane-exponent
 *  table, which the window from task 0 zeroes. */
NUMKONG_INLINE void nk_attention_pack_mxfp8e4m3_serial_(
    nk_mxfp8e4m3_cref_t const *keys, nk_mxfp8e4m3_cref_t const *values, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, nk_size_t key_stride,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
    nk_capability_t capability) {

    nk_size_t const codes_bytes = depth, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e4m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)payload_base + payload_offset + plane_index * slot_positions * unit_bytes;
            nk_attention_cache_rows_serial_((nk_u8_t const *)operand->elements + key_offsets[segment_idx] * stride +
                                                key_value_head_idx * codes_bytes,
                                            (nk_u8_t const *)operand->scales +
                                                key_offsets[segment_idx] * (stride * blocks / codes_bytes) +
                                                key_value_head_idx * blocks,
                                            stride, position_count, codes_bytes, blocks, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, unit_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, position_count, blocks);
        }
    }
}

/** MXFP8 E5M2 packing core: each plane's rows as cached, codes then UE8M0 scale codes, zeroed
 *  past the segment's keys, its exponent entry over them, and the padding of the plane-exponent
 *  table, which the window from task 0 zeroes. */
NUMKONG_INLINE void nk_attention_pack_mxfp8e5m2_serial_(
    nk_mxfp8e5m2_cref_t const *keys, nk_mxfp8e5m2_cref_t const *values, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, nk_size_t key_stride,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
    nk_capability_t capability) {

    nk_size_t const codes_bytes = depth, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, unit_bytes, capability);
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                                   key_offsets, segment_count);
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e5m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)payload_base + payload_offset + plane_index * slot_positions * unit_bytes;
            nk_attention_cache_rows_serial_((nk_u8_t const *)operand->elements + key_offsets[segment_idx] * stride +
                                                key_value_head_idx * codes_bytes,
                                            (nk_u8_t const *)operand->scales +
                                                key_offsets[segment_idx] * (stride * blocks / codes_bytes) +
                                                key_value_head_idx * blocks,
                                            stride, position_count, codes_bytes, blocks, plane);
            nk_attention_pack_zero_rows_serial_(plane, position_count, slot_positions, unit_bytes);
            plane_exponents[2 * segment_idx * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, position_count, blocks);
        }
    }
}

/** BF16 append core: rows of each task's K/V head after its segment's keys, through the pack's
 *  own row writer, and the segment's length advanced with its last head. */
NUMKONG_INLINE void nk_attention_append_bf16_serial_(nk_bf16_t const *keys, nk_bf16_t const *values,
                                                     nk_u32_t const *append_counts, nk_size_t key_stride,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, depth * sizeof(nk_f32_t), &row_segment, &first_row);
        nk_attention_pack_rows_bf16_serial_(
            keys, key_stride, values, value_stride, task.first_row, task.rows, task.key_value_head, depth,
            (nk_f32_t *)task.keys_plane + task.length * depth, (nk_f32_t *)task.values_plane + task.length * depth);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_serial_ for F16. */
NUMKONG_INLINE void nk_attention_append_f16_serial_(nk_f16_t const *keys, nk_f16_t const *values,
                                                    nk_u32_t const *append_counts, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, depth * sizeof(nk_f32_t), &row_segment, &first_row);
        nk_attention_pack_rows_f16_serial_(
            keys, key_stride, values, value_stride, task.first_row, task.rows, task.key_value_head, depth,
            (nk_f32_t *)task.keys_plane + task.length * depth, (nk_f32_t *)task.values_plane + task.length * depth);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_serial_ for E4M3. */
NUMKONG_INLINE void nk_attention_append_e4m3_serial_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                     nk_u32_t const *append_counts, nk_size_t key_stride,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, depth * sizeof(nk_f32_t), &row_segment, &first_row);
        nk_attention_pack_rows_e4m3_serial_(
            keys, key_stride, values, value_stride, task.first_row, task.rows, task.key_value_head, depth,
            (nk_f32_t *)task.keys_plane + task.length * depth, (nk_f32_t *)task.values_plane + task.length * depth);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_serial_ for I8. */
NUMKONG_INLINE void nk_attention_append_i8_serial_(nk_i8_t const *keys, nk_i8_t const *values,
                                                   nk_u32_t const *append_counts, nk_size_t key_stride,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, depth, &row_segment, &first_row);
        nk_attention_pack_rows_i8_serial_(keys, key_stride, values, value_stride, task.first_row, task.rows,
                                          task.key_value_head, depth, (nk_i8_t *)task.keys_plane + task.length * depth,
                                          (nk_i8_t *)task.values_plane + task.length * depth);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Refuses NVFP4 rows whose tensor scales differ from the pack's, which its rows assume, and sets
 *  the header's @c mismatched word for them, which stays set until the next pack. */
NUMKONG_INLINE nk_status_t nk_attention_append_tensor_scales_serial_(nk_nvfp4_cref_t const *keys,
                                                                     nk_nvfp4_cref_t const *values,
                                                                     void *key_value_packed) {
    nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)key_value_packed;
    if (nk_cross_tensor_scale_serial_(keys->tensor_scale) == header->key_tensor_scale &&
        nk_cross_tensor_scale_serial_(values->tensor_scale) == header->value_tensor_scale)
        return nk_success_k;
    header->mismatched = 1;
    return nk_pack_mismatch_k;
}

/** @c nk_attention_append_bf16_serial_ for NVFP4. */
NUMKONG_INLINE void nk_attention_append_nvfp4_serial_(nk_nvfp4_cref_t const *keys, nk_nvfp4_cref_t const *values,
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
        nk_attention_pack_rows_nvfp4_serial_(keys, key_stride, values, value_stride, task.first_row, task.rows,
                                             task.key_value_head, depth,
                                             (nk_u8_t *)task.keys_plane + task.length * row_bytes,
                                             (nk_u8_t *)task.values_plane + task.length * row_bytes);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** MXFP4 append core: new rows into each plane as cached, then the plane's exponent entry over
 *  all its rows; rows keep their own codes, so a moved entry rewrites none of them. */
NUMKONG_INLINE void nk_attention_append_mxfp4_serial_(nk_mxfp4_cref_t const *keys, nk_mxfp4_cref_t const *values,
                                                      nk_u32_t const *append_counts, nk_size_t key_stride,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                           key_offsets, segment_count);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, unit_bytes, &row_segment, &first_row);
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp4_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_attention_cache_rows_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.rows, codes_bytes, blocks, plane + task.length * unit_bytes);
            plane_exponents[2 * task.segment * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, task.length + task.rows, blocks);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** MXFP6 E2M3 append core: new rows into each plane as cached, then the plane's exponent entry over
 *  all its rows; rows keep their own codes, so a moved entry rewrites none of them. */
NUMKONG_INLINE void nk_attention_append_mxfp6e2m3_serial_(nk_mxfp6e2m3_cref_t const *keys,
                                                          nk_mxfp6e2m3_cref_t const *values,
                                                          nk_u32_t const *append_counts, nk_size_t key_stride,
                                                          nk_size_t value_stride, void *key_value_packed,
                                                          nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const codes_bytes = depth, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                           key_offsets, segment_count);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, unit_bytes, &row_segment, &first_row);
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e2m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_attention_cache_rows_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.rows, codes_bytes, blocks, plane + task.length * unit_bytes);
            plane_exponents[2 * task.segment * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, task.length + task.rows, blocks);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** MXFP6 E3M2 append core: new rows into each plane as cached, then the plane's exponent entry over
 *  all its rows; rows keep their own codes, so a moved entry rewrites none of them. */
NUMKONG_INLINE void nk_attention_append_mxfp6e3m2_serial_(nk_mxfp6e3m2_cref_t const *keys,
                                                          nk_mxfp6e3m2_cref_t const *values,
                                                          nk_u32_t const *append_counts, nk_size_t key_stride,
                                                          nk_size_t value_stride, void *key_value_packed,
                                                          nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const codes_bytes = depth, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                           key_offsets, segment_count);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, unit_bytes, &row_segment, &first_row);
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e3m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_attention_cache_rows_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.rows, codes_bytes, blocks, plane + task.length * unit_bytes);
            plane_exponents[2 * task.segment * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, task.length + task.rows, blocks);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** MXFP8 E4M3 append core: new rows into each plane as cached, then the plane's exponent entry over
 *  all its rows; rows keep their own codes, so a moved entry rewrites none of them. */
NUMKONG_INLINE void nk_attention_append_mxfp8e4m3_serial_(nk_mxfp8e4m3_cref_t const *keys,
                                                          nk_mxfp8e4m3_cref_t const *values,
                                                          nk_u32_t const *append_counts, nk_size_t key_stride,
                                                          nk_size_t value_stride, void *key_value_packed,
                                                          nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const codes_bytes = depth, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                           key_offsets, segment_count);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, unit_bytes, &row_segment, &first_row);
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e4m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_attention_cache_rows_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.rows, codes_bytes, blocks, plane + task.length * unit_bytes);
            plane_exponents[2 * task.segment * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, task.length + task.rows, blocks);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** MXFP8 E5M2 append core: new rows into each plane as cached, then the plane's exponent entry over
 *  all its rows; rows keep their own codes, so a moved entry rewrites none of them. */
NUMKONG_INLINE void nk_attention_append_mxfp8e5m2_serial_(nk_mxfp8e5m2_cref_t const *keys,
                                                          nk_mxfp8e5m2_cref_t const *values,
                                                          nk_u32_t const *append_counts, nk_size_t key_stride,
                                                          nk_size_t value_stride, void *key_value_packed,
                                                          nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const codes_bytes = depth, blocks = depth / 32, unit_bytes = codes_bytes + blocks;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, 1, unit_bytes,
                                                                           key_offsets, segment_count);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, unit_bytes, &row_segment, &first_row);
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e5m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_u8_t *plane = (nk_u8_t *)(plane_index < key_value_head_count ? task.keys_plane : task.values_plane);
            nk_attention_cache_rows_serial_(
                (nk_u8_t const *)operand->elements + task.first_row * stride + task.key_value_head * codes_bytes,
                (nk_u8_t const *)operand->scales + task.first_row * (stride * blocks / codes_bytes) +
                    task.key_value_head * blocks,
                stride, task.rows, codes_bytes, blocks, plane + task.length * unit_bytes);
            plane_exponents[2 * task.segment * key_value_head_count + plane_index] = nk_attention_plane_exponent_ue8m0_(
                plane + codes_bytes, unit_bytes, task.length + task.rows, blocks);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Second sweep of one BF16 query row: adds the value rows of @p values_plane from
 *  @p key_begin up to @p key_end, each times 2 to the power of its score times @p scale2
 *  less @p max2, rounded to BF16, into the zeroed @p output_row; returns the sum of the
 *  weights before rounding. */
NUMKONG_INLINE nk_f32_t nk_attention_sweep_bf16_serial_(nk_byte_t const *query_row, nk_f32_t const *keys_plane,
                                                        nk_f32_t const *values_plane, nk_size_t key_begin,
                                                        nk_size_t key_end, nk_size_t depth, nk_f32_t scale2,
                                                        nk_f32_t max2, nk_f32_t *output_row) {
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_f32_t score = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            score += nk_attention_load_bf16_serial_(query_row + channel_idx * sizeof(nk_bf16_t)) *
                     keys_plane[position_idx * depth + channel_idx];
        nk_f32_t const weight = nk_f32_exp2_serial_(score * scale2 - max2);
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_bf16_weight_serial_(weight);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability * values_plane[position_idx * depth + channel_idx];
    }
    return weights_sum;
}

/**
 *  @brief BF16 attention core: exact two-sweep softmax attention per (query token, head) task.
 *
 *  Per query row: sweep 1 finds the row maximum of score · scale₂; sweep 2 recomputes the scores,
 *  accumulating V rows weighted by 2^(score · scale₂ − max₂) straight into the output row, used as
 *  the accumulator, then normalizes by the accumulated sum. With no scratch, @p depth and
 *  @c position_count are unbounded. Recomputing scores costs ~1.5× the arithmetic of a buffered
 *  implementation and buys exact width-agnosticism with zero allocations. Row @c r reads only the
 *  keys that @p band shows to its position, and when @p log_sum_exp is not null, it receives the
 *  row's natural log of Σ exp(score · scale).
 */
NUMKONG_INLINE void nk_attention_packed_bf16_serial_(nk_bf16_t const *queries, void const *key_value_packed,
                                                     nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,
                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *query_offsets, nk_size_t query_stride,
                                                     nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end) {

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
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_size_t const plane_floats = slot_positions * depth;
            nk_f32_t const *keys_plane = (nk_f32_t const *)(payload_base + payload_offsets[segment_idx]) +
                                         (head_idx / head_group_size) * plane_floats;
            nk_f32_t const *values_plane = keys_plane + key_value_head_count * plane_floats;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                char const *query_row = (char const *)queries + (query_first + row_idx) * query_stride +
                                        head_idx * depth * sizeof(nk_bf16_t);
                nk_f32_t *output_row = output + (query_first + row_idx) * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_f32_t score = 0;
                    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                        score += nk_attention_load_bf16_serial_(query_row + channel_idx * sizeof(nk_bf16_t)) *
                                 keys_plane[position_idx * depth + channel_idx];
                    nk_f32_t const scaled2 = score * scale2;
                    if (scaled2 > max2) max2 = scaled2;
                }
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                nk_f32_t const weights_sum = nk_attention_sweep_bf16_serial_((nk_byte_t const *)query_row, keys_plane,
                                                                             values_plane, key_begin, key_end, depth,
                                                                             scale2, max2, output_row);
                nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] *= inverse_sum;
                if (log_sum_exp)
                    log_sum_exp[(query_first + row_idx) * head_count + head_idx] = nk_attention_log_sum_exp_serial_(
                        max2, weights_sum);
            }
        }
    }
}

/** Second sweep of one F16 query row: adds the value rows of @p values_plane from
 *  @p key_begin up to @p key_end, each times 2 to the power of its score times @p scale2
 *  less @p max2, rounded to F16, into the zeroed @p output_row; returns the sum of the
 *  weights before rounding. */
NUMKONG_INLINE nk_f32_t nk_attention_sweep_f16_serial_(nk_byte_t const *query_row, nk_f32_t const *keys_plane,
                                                       nk_f32_t const *values_plane, nk_size_t key_begin,
                                                       nk_size_t key_end, nk_size_t depth, nk_f32_t scale2,
                                                       nk_f32_t max2, nk_f32_t *output_row) {
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_f32_t score = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            score += nk_attention_load_f16_serial_(query_row + channel_idx * sizeof(nk_f16_t)) *
                     keys_plane[position_idx * depth + channel_idx];
        nk_f32_t const weight = nk_f32_exp2_serial_(score * scale2 - max2);
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_f16_weight_serial_(weight);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability * values_plane[position_idx * depth + channel_idx];
    }
    return weights_sum;
}

/**
 *  @brief F16 attention core: exact two-sweep softmax attention per (query token, head) task.
 *
 *  Per query row: sweep 1 finds the row maximum of score · scale₂; sweep 2 recomputes the scores,
 *  accumulating V rows weighted by 2^(score · scale₂ − max₂) straight into the output row, used as
 *  the accumulator, then normalizes by the accumulated sum. With no scratch, @p depth and
 *  @c position_count are unbounded. Recomputing scores costs ~1.5× the arithmetic of a buffered
 *  implementation and buys exact width-agnosticism with zero allocations. Row @c r reads only the
 *  keys that @p band shows to its position, and when @p log_sum_exp is not null, it receives the
 *  row's natural log of Σ exp(score · scale).
 */
NUMKONG_INLINE void nk_attention_packed_f16_serial_(nk_f16_t const *queries, void const *key_value_packed,
                                                    nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,
                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *query_offsets, nk_size_t query_stride,
                                                    nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end) {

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
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_size_t const plane_floats = slot_positions * depth;
            nk_f32_t const *keys_plane = (nk_f32_t const *)(payload_base + payload_offsets[segment_idx]) +
                                         (head_idx / head_group_size) * plane_floats;
            nk_f32_t const *values_plane = keys_plane + key_value_head_count * plane_floats;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                char const *query_row = (char const *)queries + (query_first + row_idx) * query_stride +
                                        head_idx * depth * sizeof(nk_f16_t);
                nk_f32_t *output_row = output + (query_first + row_idx) * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_f32_t score = 0;
                    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                        score += nk_attention_load_f16_serial_(query_row + channel_idx * sizeof(nk_f16_t)) *
                                 keys_plane[position_idx * depth + channel_idx];
                    nk_f32_t const scaled2 = score * scale2;
                    if (scaled2 > max2) max2 = scaled2;
                }
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                nk_f32_t const weights_sum = nk_attention_sweep_f16_serial_((nk_byte_t const *)query_row, keys_plane,
                                                                            values_plane, key_begin, key_end, depth,
                                                                            scale2, max2, output_row);
                nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] *= inverse_sum;
                if (log_sum_exp)
                    log_sum_exp[(query_first + row_idx) * head_count + head_idx] = nk_attention_log_sum_exp_serial_(
                        max2, weights_sum);
            }
        }
    }
}

/** Second sweep of one E4M3 query row: adds the value rows of @p values_plane from
 *  @p key_begin up to @p key_end, each times 2 to the power of its score times @p scale2
 *  less @p max2, rounded to F16, into the zeroed @p output_row; returns the sum of the
 *  weights before rounding. */
NUMKONG_INLINE nk_f32_t nk_attention_sweep_e4m3_serial_(nk_byte_t const *query_row, nk_f32_t const *keys_plane,
                                                        nk_f32_t const *values_plane, nk_size_t key_begin,
                                                        nk_size_t key_end, nk_size_t depth, nk_f32_t scale2,
                                                        nk_f32_t max2, nk_f32_t *output_row) {
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_f32_t score = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            score += nk_attention_load_e4m3_serial_(query_row + channel_idx * sizeof(nk_e4m3_t)) *
                     keys_plane[position_idx * depth + channel_idx];
        nk_f32_t const weight = nk_f32_exp2_serial_(score * scale2 - max2);
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_f16_weight_serial_(weight);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability * values_plane[position_idx * depth + channel_idx];
    }
    return weights_sum;
}

/**
 *  @brief E4M3 attention core: exact two-sweep softmax attention per (query token, head) task.
 *
 *  Per query row: sweep 1 finds the row maximum of score · scale₂; sweep 2 recomputes the scores,
 *  accumulating V rows weighted by 2^(score · scale₂ − max₂) straight into the output row, used as
 *  the accumulator, then normalizes by the accumulated sum. With no scratch, @p depth and
 *  @c position_count are unbounded. Recomputing scores costs ~1.5× the arithmetic of a buffered
 *  implementation and buys exact width-agnosticism with zero allocations. Row @c r reads only the
 *  keys that @p band shows to its position, and when @p log_sum_exp is not null, it receives the
 *  row's natural log of Σ exp(score · scale).
 */
NUMKONG_INLINE void nk_attention_packed_e4m3_serial_(nk_e4m3_t const *queries, void const *key_value_packed,
                                                     nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,
                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *query_offsets, nk_size_t query_stride,
                                                     nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end) {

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
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_size_t const plane_floats = slot_positions * depth;
            nk_f32_t const *keys_plane = (nk_f32_t const *)(payload_base + payload_offsets[segment_idx]) +
                                         (head_idx / head_group_size) * plane_floats;
            nk_f32_t const *values_plane = keys_plane + key_value_head_count * plane_floats;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                char const *query_row = (char const *)queries + (query_first + row_idx) * query_stride +
                                        head_idx * depth * sizeof(nk_e4m3_t);
                nk_f32_t *output_row = output + (query_first + row_idx) * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_f32_t score = 0;
                    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                        score += nk_attention_load_e4m3_serial_(query_row + channel_idx * sizeof(nk_e4m3_t)) *
                                 keys_plane[position_idx * depth + channel_idx];
                    nk_f32_t const scaled2 = score * scale2;
                    if (scaled2 > max2) max2 = scaled2;
                }
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                nk_f32_t const weights_sum = nk_attention_sweep_e4m3_serial_((nk_byte_t const *)query_row, keys_plane,
                                                                             values_plane, key_begin, key_end, depth,
                                                                             scale2, max2, output_row);
                nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] *= inverse_sum;
                if (log_sum_exp)
                    log_sum_exp[(query_first + row_idx) * head_count + head_idx] = nk_attention_log_sum_exp_serial_(
                        max2, weights_sum);
            }
        }
    }
}

/** I8 attention core: exact I32 scores, U8-quantized weights, same row ranges and outputs as
 *  @c nk_attention_serial_. */
NUMKONG_INLINE void nk_attention_packed_i8_serial_(                                                 //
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
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_size_t const plane_bytes = slot_positions * depth;
            nk_i8_t const *keys_plane = (nk_i8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                        (head_idx / head_group_size) * plane_bytes;
            nk_i8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_i8_t const *query_row = (nk_i8_t const *)((char const *)queries +
                                                             (query_first + row_idx) * query_stride) +
                                           head_idx * depth;
                nk_f32_t *output_row = output + (query_first + row_idx) * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN; // scores are exact I32 integer dots; row max found before quantizing
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_i32_t score = 0;
                    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                        score += (nk_i32_t)query_row[channel_idx] *
                                 (nk_i32_t)keys_plane[position_idx * depth + channel_idx];
                    nk_f32_t const scaled2 = (nk_f32_t)score * scale2;
                    if (scaled2 > max2) max2 = scaled2;
                }
                nk_f32_t sum_weights = 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_i32_t score = 0;
                    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                        score += (nk_i32_t)query_row[channel_idx] *
                                 (nk_i32_t)keys_plane[position_idx * depth + channel_idx];
                    nk_f32_t const weight_f32 = nk_f32_exp2_serial_((nk_f32_t)score * scale2 - max2);
                    nk_u32_t const weight_u8 = (nk_u32_t)(weight_f32 * 255.0f + 0.5f);
                    if (weight_u8 == 0) continue;
                    sum_weights += (nk_f32_t)weight_u8;
                    nk_f32_t const weight = (nk_f32_t)weight_u8;
                    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                        output_row[channel_idx] += weight * (nk_f32_t)values_plane[position_idx * depth + channel_idx];
                }
                nk_f32_t const inverse_sum = sum_weights > 0 ? 1 / sum_weights : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] *= inverse_sum;
                if (log_sum_exp)
                    log_sum_exp[(query_first + row_idx) * head_count + head_idx] = nk_attention_log_sum_exp_serial_(
                        max2, sum_weights / 255.0f);
            }
        }
    }
}

/** Attends one NVFP4 query row over the cached raw rows @p key_begin up to @p key_end of a key
 *  and value plane pair, the largest score first and then the weighted values into
 *  @p output_row, normalized by @p value_tensor_scale, and the log-sum-exp into @p log_sum_exp
 *  unless it is null. */
NUMKONG_INLINE void nk_attention_row_nvfp4_serial_(nk_u8_t const *query_row, nk_u8_t const *query_row_scales,
                                                   nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                   nk_size_t row_bytes, nk_size_t key_begin, nk_size_t key_end,
                                                   nk_size_t depth, nk_f32_t scale2, nk_i32_t exponent,
                                                   nk_f32_t value_tensor_scale, nk_f32_t *output_row,
                                                   nk_f32_t *log_sum_exp) {
    nk_f32_t max2 = NUMKONG_F32_MIN;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_u8_t const *key_row = keys_plane + position_idx * row_bytes;
        nk_f32_t score = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            score += nk_attention_load_nvfp4_serial_(query_row, query_row_scales, channel_idx) *
                     nk_attention_load_nvfp4_serial_(key_row, key_row + depth / 2, channel_idx);
        nk_f32_t const scaled2 = nk_scale_f32_serial_(score * scale2, exponent);
        if (scaled2 > max2) max2 = scaled2;
    }
    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_u8_t const *key_row = keys_plane + position_idx * row_bytes;
        nk_f32_t score = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            score += nk_attention_load_nvfp4_serial_(query_row, query_row_scales, channel_idx) *
                     nk_attention_load_nvfp4_serial_(key_row, key_row + depth / 2, channel_idx);
        nk_f32_t const weight = nk_f32_exp2_serial_(nk_scale_f32_serial_(score * scale2, exponent) - max2);
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_f16_weight_serial_(weight);
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability *
                                       nk_attention_load_nvfp4_serial_(value_row, value_row + depth / 2, channel_idx);
    }
    // The partition divides first, so a tensor scale near F32's smallest keeps its outputs
    nk_f32_t const inverse = weights_sum > 0 ? 1 / weights_sum : 0;
    for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
        output_row[channel_idx] = output_row[channel_idx] * inverse * value_tensor_scale;
    if (log_sum_exp) *log_sum_exp = nk_attention_log_sum_exp_serial_(max2, weights_sum);
}

/** NVFP4 attention core: @c nk_attention_packed_bf16_serial_ over decoded queries, with the query
 *  and key tensor scales in the score multiplier, and the value one in the normalization. */
NUMKONG_INLINE void nk_attention_packed_nvfp4_serial_(nk_nvfp4_cref_t const *queries, void const *key_value_packed,
                                                      nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,
                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *query_offsets, nk_size_t query_stride,
                                                      nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 16 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 8, row_bytes = depth / 2 + depth / 16;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(
        nk_cross_tensor_scale_serial_(queries->tensor_scale), header->key_tensor_scale);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_ * factor.mantissa;

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_size_t const plane_bytes = slot_positions * row_bytes;
            nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                        (head_idx / head_group_size) * plane_bytes;
            nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth / 2;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 16;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_row_nvfp4_serial_(
                    query_row, query_row_scales, keys_plane, values_plane, row_bytes, key_begin, key_end, depth, scale2,
                    factor.exponent, header->value_tensor_scale, output_row,
                    log_sum_exp ? log_sum_exp + token * head_count + head_idx : NUMKONG_NULL);
            }
        }
    }
}

/** Second sweep of one MXFP4 query row: adds the cached value rows of @p values_plane at
 *  @p value_exponent from @p key_begin up to @p key_end, each times 2 to the power of its
 *  score less @p max2, rounded to BF16, into the zeroed @p output_row; returns the sum of the
 *  weights before rounding. */
NUMKONG_INLINE nk_f32_t nk_attention_sweep_mxfp4_serial_(nk_u8_t const *query_row, nk_u8_t const *query_row_scales,
                                                         nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                         nk_size_t row_bytes, nk_i8_t key_exponent,
                                                         nk_i8_t value_exponent, nk_size_t key_begin, nk_size_t key_end,
                                                         nk_size_t depth, nk_f32_t scale2, nk_f32_t max2,
                                                         nk_f32_t *output_row) {
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp4_serial_(query_row, query_row_scales, keys_plane + position_idx * row_bytes,
                                             key_exponent, depth, scale2) -
            max2);
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_bf16_weight_serial_(weight);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability *
                                       nk_attention_plane_mxfp4_serial_(value_row, value_exponent, depth, channel_idx);
    }
    return weights_sum;
}

/**
 *  @brief MXFP4 attention core: @c nk_attention_packed_bf16_serial_ over the planes of
 *      @c nk_attention_pack_mxfp4_serial_.
 *
 *  Scores come from @c nk_attention_score_mxfp4_serial_, so queries of any scales round once. Each
 *  row accumulates value rows under their plane's base and applies 2 to that base along with the
 *  normalization, rounding once per output.
 */
NUMKONG_INLINE void nk_attention_packed_mxfp4_serial_(nk_mxfp4_cref_t const *queries, void const *key_value_packed,
                                                      nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,
                                                      nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *query_offsets, nk_size_t query_stride,
                                                      nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth / 2) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 16, row_bytes = (depth / 2) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                        key_value_head_idx * slot_positions * row_bytes;
            nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth / 2;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_f32_t const scaled2 = nk_attention_score_mxfp4_serial_(query_row, query_row_scales,
                                                                              keys_plane + position_idx * row_bytes,
                                                                              key_exponent, depth, scale2);
                    if (scaled2 > max2) max2 = scaled2;
                }
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                nk_f32_t const weights_sum = nk_attention_sweep_mxfp4_serial_(
                    query_row, query_row_scales, keys_plane, values_plane, row_bytes, key_exponent, value_exponent,
                    key_begin, key_end, depth, scale2, max2, output_row);
                nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] = nk_scale_f32_serial_(output_row[channel_idx] * inverse_sum, value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(max2, weights_sum);
            }
        }
    }
}

/** Second sweep of one MXFP6 E2M3 query row: adds the cached value rows of @p values_plane at
 *  @p value_exponent from @p key_begin up to @p key_end, each times 2 to the power of its
 *  score less @p max2, rounded to BF16, into the zeroed @p output_row; returns the sum of the
 *  weights before rounding. */
NUMKONG_INLINE nk_f32_t nk_attention_sweep_mxfp6e2m3_serial_(nk_u8_t const *query_row, nk_u8_t const *query_row_scales,
                                                             nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                             nk_size_t row_bytes, nk_i8_t key_exponent,
                                                             nk_i8_t value_exponent, nk_size_t key_begin,
                                                             nk_size_t key_end, nk_size_t depth, nk_f32_t scale2,
                                                             nk_f32_t max2, nk_f32_t *output_row) {
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp6e2m3_serial_(query_row, query_row_scales, keys_plane + position_idx * row_bytes,
                                                 key_exponent, depth, scale2) -
            max2);
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_bf16_weight_serial_(weight);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability * nk_attention_plane_mxfp6e2m3_serial_(value_row, value_exponent,
                                                                                          depth, channel_idx);
    }
    return weights_sum;
}

/** @c nk_attention_packed_mxfp4_serial_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_packed_mxfp6e2m3_serial_(
    nk_mxfp6e2m3_cref_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32, row_bytes = (depth) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                        key_value_head_idx * slot_positions * row_bytes;
            nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_f32_t const scaled2 = nk_attention_score_mxfp6e2m3_serial_(query_row, query_row_scales,
                                                                                  keys_plane + position_idx * row_bytes,
                                                                                  key_exponent, depth, scale2);
                    if (scaled2 > max2) max2 = scaled2;
                }
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                nk_f32_t const weights_sum = nk_attention_sweep_mxfp6e2m3_serial_(
                    query_row, query_row_scales, keys_plane, values_plane, row_bytes, key_exponent, value_exponent,
                    key_begin, key_end, depth, scale2, max2, output_row);
                nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] = nk_scale_f32_serial_(output_row[channel_idx] * inverse_sum, value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(max2, weights_sum);
            }
        }
    }
}

/** Second sweep of one MXFP6 E3M2 query row: adds the cached value rows of @p values_plane at
 *  @p value_exponent from @p key_begin up to @p key_end, each times 2 to the power of its
 *  score less @p max2, rounded to BF16, into the zeroed @p output_row; returns the sum of the
 *  weights before rounding. */
NUMKONG_INLINE nk_f32_t nk_attention_sweep_mxfp6e3m2_serial_(nk_u8_t const *query_row, nk_u8_t const *query_row_scales,
                                                             nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                             nk_size_t row_bytes, nk_i8_t key_exponent,
                                                             nk_i8_t value_exponent, nk_size_t key_begin,
                                                             nk_size_t key_end, nk_size_t depth, nk_f32_t scale2,
                                                             nk_f32_t max2, nk_f32_t *output_row) {
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp6e3m2_serial_(query_row, query_row_scales, keys_plane + position_idx * row_bytes,
                                                 key_exponent, depth, scale2) -
            max2);
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_bf16_weight_serial_(weight);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability * nk_attention_plane_mxfp6e3m2_serial_(value_row, value_exponent,
                                                                                          depth, channel_idx);
    }
    return weights_sum;
}

/** @c nk_attention_packed_mxfp4_serial_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_packed_mxfp6e3m2_serial_(
    nk_mxfp6e3m2_cref_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32, row_bytes = (depth) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                        key_value_head_idx * slot_positions * row_bytes;
            nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_f32_t const scaled2 = nk_attention_score_mxfp6e3m2_serial_(query_row, query_row_scales,
                                                                                  keys_plane + position_idx * row_bytes,
                                                                                  key_exponent, depth, scale2);
                    if (scaled2 > max2) max2 = scaled2;
                }
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                nk_f32_t const weights_sum = nk_attention_sweep_mxfp6e3m2_serial_(
                    query_row, query_row_scales, keys_plane, values_plane, row_bytes, key_exponent, value_exponent,
                    key_begin, key_end, depth, scale2, max2, output_row);
                nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] = nk_scale_f32_serial_(output_row[channel_idx] * inverse_sum, value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(max2, weights_sum);
            }
        }
    }
}

/** Second sweep of one MXFP8 E4M3 query row: adds the cached value rows of @p values_plane at
 *  @p value_exponent from @p key_begin up to @p key_end, each times 2 to the power of its
 *  score less @p max2, rounded to BF16, into the zeroed @p output_row; returns the sum of the
 *  weights before rounding. */
NUMKONG_INLINE nk_f32_t nk_attention_sweep_mxfp8e4m3_serial_(nk_u8_t const *query_row, nk_u8_t const *query_row_scales,
                                                             nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                             nk_size_t row_bytes, nk_i8_t key_exponent,
                                                             nk_i8_t value_exponent, nk_size_t key_begin,
                                                             nk_size_t key_end, nk_size_t depth, nk_f32_t scale2,
                                                             nk_f32_t max2, nk_f32_t *output_row) {
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp8e4m3_serial_(query_row, query_row_scales, keys_plane + position_idx * row_bytes,
                                                 key_exponent, depth, scale2) -
            max2);
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_bf16_weight_serial_(weight);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability * nk_attention_plane_mxfp8e4m3_serial_(value_row, value_exponent,
                                                                                          depth, channel_idx);
    }
    return weights_sum;
}

/** @c nk_attention_packed_mxfp4_serial_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_packed_mxfp8e4m3_serial_(
    nk_mxfp8e4m3_cref_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32, row_bytes = (depth) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                        key_value_head_idx * slot_positions * row_bytes;
            nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_f32_t const scaled2 = nk_attention_score_mxfp8e4m3_serial_(query_row, query_row_scales,
                                                                                  keys_plane + position_idx * row_bytes,
                                                                                  key_exponent, depth, scale2);
                    if (scaled2 > max2) max2 = scaled2;
                }
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                nk_f32_t const weights_sum = nk_attention_sweep_mxfp8e4m3_serial_(
                    query_row, query_row_scales, keys_plane, values_plane, row_bytes, key_exponent, value_exponent,
                    key_begin, key_end, depth, scale2, max2, output_row);
                nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] = nk_scale_f32_serial_(output_row[channel_idx] * inverse_sum, value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(max2, weights_sum);
            }
        }
    }
}

/** Second sweep of one MXFP8 E5M2 query row: adds the cached value rows of @p values_plane at
 *  @p value_exponent from @p key_begin up to @p key_end, each times 2 to the power of its
 *  score less @p max2, rounded to BF16, into the zeroed @p output_row; returns the sum of the
 *  weights before rounding. */
NUMKONG_INLINE nk_f32_t nk_attention_sweep_mxfp8e5m2_serial_(nk_u8_t const *query_row, nk_u8_t const *query_row_scales,
                                                             nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                             nk_size_t row_bytes, nk_i8_t key_exponent,
                                                             nk_i8_t value_exponent, nk_size_t key_begin,
                                                             nk_size_t key_end, nk_size_t depth, nk_f32_t scale2,
                                                             nk_f32_t max2, nk_f32_t *output_row) {
    nk_f32_t weights_sum = 0;
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp8e5m2_serial_(query_row, query_row_scales, keys_plane + position_idx * row_bytes,
                                                 key_exponent, depth, scale2) -
            max2);
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        weights_sum += weight;
        nk_f32_t const probability = nk_attention_bf16_weight_serial_(weight);
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            output_row[channel_idx] += probability * nk_attention_plane_mxfp8e5m2_serial_(value_row, value_exponent,
                                                                                          depth, channel_idx);
    }
    return weights_sum;
}

/** @c nk_attention_packed_mxfp4_serial_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_packed_mxfp8e5m2_serial_(
    nk_mxfp8e5m2_cref_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32, row_bytes = (depth) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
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
            nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                        key_value_head_idx * slot_positions * row_bytes;
            nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_size_t const token = query_first + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_f32_t max2 = NUMKONG_F32_MIN;
                for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
                    nk_f32_t const scaled2 = nk_attention_score_mxfp8e5m2_serial_(query_row, query_row_scales,
                                                                                  keys_plane + position_idx * row_bytes,
                                                                                  key_exponent, depth, scale2);
                    if (scaled2 > max2) max2 = scaled2;
                }
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) output_row[channel_idx] = 0;
                nk_f32_t const weights_sum = nk_attention_sweep_mxfp8e5m2_serial_(
                    query_row, query_row_scales, keys_plane, values_plane, row_bytes, key_exponent, value_exponent,
                    key_begin, key_end, depth, scale2, max2, output_row);
                nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    output_row[channel_idx] = nk_scale_f32_serial_(output_row[channel_idx] * inverse_sum, value_base);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(max2, weights_sum);
            }
        }
    }
}

/** One channel's dO · (V − O) for @p value at 2 to @p value_exponent, as a product of mantissas
 *  standing at 2 to @p exponent, from V and O halved first so their difference never overflows:
 *  zero for a zero term, and not finite where an operand is not. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_centered_serial_(nk_f32_t output_gradient, nk_f32_t value,
                                                               nk_i32_t value_exponent, nk_f32_t output,
                                                               nk_i32_t *exponent) NUMKONG_STREAMABLE_ {
    nk_f32_t const difference = nk_scale_f32_serial_(value, value_exponent - 1) - nk_scale_f32_serial_(output, -1);
    *exponent = 0;
    if (!nk_f32_is_finite_serial_(output_gradient) || !nk_f32_is_finite_serial_(difference))
        return output_gradient * difference;
    if (output_gradient == 0 || difference == 0) return 0;
    nk_i32_t gradient_exponent, difference_exponent;
    nk_f32_t const product = nk_split_f32_serial_(output_gradient, &gradient_exponent) *
                             nk_split_f32_serial_(difference, &difference_exponent);
    *exponent = gradient_exponent + difference_exponent + 1;
    return product;
}

/** The total of @p count compensated lane sums, with sums at @p sums and compensations at
 *  @p compensations, that SIMD tiers keep for @c nk_attention_backward_recentered_serial_. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_compensated_serial_(nk_f32_t const *sums, nk_f32_t const *compensations,
                                                                  nk_size_t count) NUMKONG_STREAMABLE_ {
    nk_f32_t sum = 0, compensation = 0, remainder = 0;
    for (nk_size_t lane = 0; lane < count; lane++) {
        nk_f32_t rounding_error = 0;
        nk_f32_two_sum_serial_(&sum, &rounding_error, sums[lane]);
        nk_f32_two_sum_serial_(&compensation, &remainder, rounding_error);
        nk_f32_two_sum_serial_(&compensation, &remainder, compensations[lane]);
    }
    return (sum + compensation) + remainder;
}

/** dS = P · (dP − D) · scale of one row and key from the sum @p centered of the
 *  @c nk_attention_backward_centered_serial_ products at 2 to @p centered_bias, where it and P and
 *  the scale are finite, which they are for finite operands, else the @p score_gradient IEEE gave:
 *  all three join as mantissas and exponents, so no small weight flushes the sum. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_recentered_serial_(nk_f32_t score_gradient, nk_f32_t centered,
                                                                 nk_i32_t centered_bias, nk_f32_t weight,
                                                                 nk_f32_t scale) NUMKONG_STREAMABLE_ {
    if (!nk_f32_is_finite_serial_(centered) || !nk_f32_is_finite_serial_(weight) || !nk_f32_is_finite_serial_(scale))
        return score_gradient;
    if (centered == 0 || weight == 0 || scale == 0) return centered * weight * scale;
    nk_i32_t centered_exponent, weight_exponent, scale_exponent;
    nk_f32_t const centered_mantissa = nk_split_f32_serial_(centered, &centered_exponent);
    nk_f32_t const weight_mantissa = nk_split_f32_serial_(weight, &weight_exponent);
    nk_f32_t const scale_mantissa = nk_split_f32_serial_(scale, &scale_exponent);
    return nk_scale_f32_serial_(centered_mantissa * weight_mantissa * scale_mantissa,
                                centered_exponent + centered_bias + weight_exponent + scale_exponent);
}

/** Whether each of the @p count rows whose bands start at @p visible_begin, empty bands aside, sees
 *  every key from @p first up to @p last; rows that see no key stage zero Q and dO, so they never
 *  need the masked path. */
NUMKONG_INLINE int nk_attention_backward_covered_serial_(nk_i32_t const *visible_begin, nk_i32_t const *visible_end,
                                                         nk_size_t count, nk_size_t first,
                                                         nk_size_t last) NUMKONG_STREAMABLE_ {
    for (nk_size_t row = 0; row < count; row++)
        if ((nk_u32_t)visible_begin[row] < (nk_u32_t)visible_end[row] &&
            ((nk_u32_t)visible_begin[row] > first || (nk_u32_t)visible_end[row] < last))
            return 0;
    return 1;
}

/** One query row's gradients over keys @p key_begin up to @p key_end, whose F32 rows start at key
 *  @p first_key, @p row_values apart. */
NUMKONG_INLINE void nk_attention_backward_row_bf16_serial_(
    nk_byte_t const *query_row, nk_f32_t const *keys, nk_f32_t const *values, nk_size_t row_values, nk_size_t first_key,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t depth, nk_f32_t const *output_gradient_row,
    nk_f32_t const *output_row, nk_f32_t row_dot, nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
    nk_f32_t *query_gradient_row, nk_f32_t *key_gradients, nk_f32_t *value_gradients,
    nk_size_t gradient_stride_floats) {
    for (nk_size_t position_index = key_begin; position_index < key_end; position_index++) {
        nk_f32_t const *key_row = keys + (position_index - first_key) * row_values;
        nk_f32_t const *value_row = values + (position_index - first_key) * row_values;
        nk_f32_t score = 0, weight_gradient = 0;
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
            score += nk_attention_load_bf16_serial_(query_row + channel_index * sizeof(nk_bf16_t)) *
                     key_row[channel_index];
            weight_gradient += output_gradient_row[channel_index] * value_row[channel_index];
        }
        nk_f32_t const weight = nk_f32_exp2_serial_(score * scale2 - log_sum_exp2);
        nk_f32_t score_gradient = weight * (weight_gradient - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
                nk_f32_t const term = nk_attention_backward_centered_serial_(output_gradient_row[channel_index],
                                                                             value_row[channel_index], 0,
                                                                             output_row[channel_index], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
                nk_f32_t const term = nk_attention_backward_centered_serial_(output_gradient_row[channel_index],
                                                                             value_row[channel_index], 0,
                                                                             output_row[channel_index], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t *key_gradient_row = key_gradients + position_index * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_index * gradient_stride_floats;
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
            value_gradient_row[channel_index] += weight * output_gradient_row[channel_index];
            query_gradient_row[channel_index] += score_gradient * key_row[channel_index];
            key_gradient_row[channel_index] += score_gradient * nk_attention_load_bf16_serial_(
                                                                    query_row + channel_index * sizeof(nk_bf16_t));
        }
    }
}

/** Zeroes the gradient rows task @p task_index owns, which every key range then adds into. */
NUMKONG_INLINE void nk_attention_backward_begin_serial_(void const *key_value_packed, nk_f32_t *query_gradient,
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
    for (nk_size_t position_index = 0; position_index < key_lengths[segment_index]; position_index++)
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
            key_gradient[first_gradient + position_index * gradient_stride_floats + channel_index] = 0;
            value_gradient[first_gradient + position_index * gradient_stride_floats + channel_index] = 0;
        }
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    for (nk_size_t token = query_offsets[segment_index]; token < query_offsets[segment_index + 1]; token++)
        for (nk_size_t channel_index = 0; channel_index < head_group_size * depth; channel_index++)
            query_gradient[token * query_gradient_stride_floats + key_value_head_index * head_group_size * depth +
                           channel_index] = 0;
}

/**
 *  @brief BF16 attention backward over keys @p key_begin up to @p key_end of task @p task_index,
 *      whose F32 rows start at @p key_begin, @p row_values apart.
 *
 *  Walks the query heads sharing the task's KV head and their rows in order, so consecutive key
 *  ranges sum every gradient as one call over all keys does. Each row takes D = dO · O, and each
 *  visible key P = 2^(score · scale₂ − lse₂) and dV += P · dO, then adds dS · K to dQ and dS · Q to
 *  dK for the score gradient dS = P · (dO · V − D) · scale.
 */
NUMKONG_INLINE void nk_attention_backward_keys_bf16_serial_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *keys, nk_f32_t const *values,
    nk_size_t row_values, nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp,
    nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end) {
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
    nk_size_t const head_end = (key_value_head_index + 1) * head_group_size;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    for (nk_size_t head_index = key_value_head_index * head_group_size; head_index < head_end; head_index++) {
        for (nk_size_t row_index = 0; row_index < row_count; row_index++) {
            nk_size_t const token = query_offsets[segment_index] + row_index;
            nk_size_t visible_begin, visible_end;
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &visible_begin,
                                        &visible_end);
            if (visible_begin < key_begin) visible_begin = key_begin;
            if (visible_end > key_end) visible_end = key_end;
            if (visible_begin >= visible_end) continue;
            nk_size_t const first_output = token * output_stride_floats + head_index * depth;
            nk_f32_t const *output_row = output + first_output;
            nk_f32_t const *output_gradient_row = output_gradient + first_output;
            nk_f32_t row_dot = 0;
            for (nk_size_t channel_index = 0; channel_index < depth; channel_index++)
                row_dot += output_gradient_row[channel_index] * output_row[channel_index];
            nk_attention_backward_row_bf16_serial_(
                (nk_byte_t const *)queries + token * query_stride + head_index * depth * sizeof(nk_bf16_t), keys,
                values, row_values, key_begin, visible_begin, visible_end, depth, output_gradient_row, output_row,
                row_dot, log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_, scale, scale2,
                query_gradient + token * query_gradient_stride_floats + head_index * depth,
                key_gradient + first_gradient, value_gradient + first_gradient, gradient_stride_floats);
        }
    }
}

/** Over F32 planes, which the pack writers of tiers with a depth limit also leave past it. */
NUMKONG_INLINE void nk_attention_backward_bf16_serial_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_stride,
    nk_size_t output_stride, nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale,
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const plane_floats = nk_attention_pack_slot_serial_(key_offsets, segment_index) * depth;
        nk_f32_t const *keys = (nk_f32_t const *)(payload_base + payload_offsets[segment_index]) +
                               task_index % key_value_head_count * plane_floats;
        nk_attention_backward_begin_serial_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                            depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                            task_index);
        nk_attention_backward_keys_bf16_serial_(
            queries, key_value_packed, keys, keys + key_value_head_count * plane_floats, depth, output, output_gradient,
            log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
            output_stride, query_gradient_stride, key_value_gradient_stride, scale, band, task_index, 0,
            key_lengths[segment_index]);
    }
}

/** One query row's gradients over keys @p key_begin up to @p key_end, whose F32 rows start at key
 *  @p first_key, @p row_values apart. */
NUMKONG_INLINE void nk_attention_backward_row_f16_serial_(nk_byte_t const *query_row, nk_f32_t const *keys,
                                                          nk_f32_t const *values, nk_size_t row_values,
                                                          nk_size_t first_key, nk_size_t key_begin, nk_size_t key_end,
                                                          nk_size_t depth, nk_f32_t const *output_gradient_row,
                                                          nk_f32_t const *output_row, nk_f32_t row_dot,
                                                          nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
                                                          nk_f32_t *query_gradient_row, nk_f32_t *key_gradients,
                                                          nk_f32_t *value_gradients, nk_size_t gradient_stride_floats) {
    for (nk_size_t position_index = key_begin; position_index < key_end; position_index++) {
        nk_f32_t const *key_row = keys + (position_index - first_key) * row_values;
        nk_f32_t const *value_row = values + (position_index - first_key) * row_values;
        nk_f32_t score = 0, weight_gradient = 0;
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
            score += nk_attention_load_f16_serial_(query_row + channel_index * sizeof(nk_f16_t)) *
                     key_row[channel_index];
            weight_gradient += output_gradient_row[channel_index] * value_row[channel_index];
        }
        nk_f32_t const weight = nk_f32_exp2_serial_(score * scale2 - log_sum_exp2);
        nk_f32_t score_gradient = weight * (weight_gradient - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
                nk_f32_t const term = nk_attention_backward_centered_serial_(output_gradient_row[channel_index],
                                                                             value_row[channel_index], 0,
                                                                             output_row[channel_index], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
                nk_f32_t const term = nk_attention_backward_centered_serial_(output_gradient_row[channel_index],
                                                                             value_row[channel_index], 0,
                                                                             output_row[channel_index], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t *key_gradient_row = key_gradients + position_index * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_index * gradient_stride_floats;
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
            value_gradient_row[channel_index] += weight * output_gradient_row[channel_index];
            query_gradient_row[channel_index] += score_gradient * key_row[channel_index];
            key_gradient_row[channel_index] += score_gradient * nk_attention_load_f16_serial_(
                                                                    query_row + channel_index * sizeof(nk_f16_t));
        }
    }
}

/**
 *  @brief F16 attention backward: per (segment, kv_head) task, the gradients of exact softmax
 *      attention, recomputing every weight from its row's log-sum-exp.
 *
 *  Zeroes the task's key and value gradient rows, then walks the query heads sharing the KV head
 *  and their rows in order, so the sums run the same way on every call. Each row takes D = dO · O,
 *  and each visible key P = 2^(score · scale₂ − lse₂) and dV += P · dO, then adds dS · K to dQ and
 *  dS · Q to dK for the score gradient dS = P · (dO · V − D) · scale.
 */
NUMKONG_INLINE void nk_attention_backward_f16_serial_(
    nk_f16_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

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
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        nk_size_t const position_count = key_lengths[segment_idx];
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const row_count = query_offsets[segment_idx + 1] - query_offsets[segment_idx];
        nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
        nk_size_t const plane_floats = slot_positions * depth;
        nk_f32_t const *keys_plane = (nk_f32_t const *)(payload_base + payload_offsets[segment_idx]) +
                                     key_value_head_idx * plane_floats;
        nk_f32_t const *values_plane = keys_plane + key_value_head_count * plane_floats;
        nk_size_t const first_gradient = key_offsets[segment_idx] * gradient_stride_floats + key_value_head_idx * depth;
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++)
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                key_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
                value_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
            }

        nk_size_t const head_end = (key_value_head_idx + 1) * head_group_size;
        for (nk_size_t head_idx = key_value_head_idx * head_group_size; head_idx < head_end; head_idx++) {
            for (nk_size_t row_idx = 0; row_idx < row_count; row_idx++) {
                nk_size_t const token = query_offsets[segment_idx] + row_idx;
                char const *query_row = (char const *)queries + token * query_stride +
                                        head_idx * depth * sizeof(nk_f16_t);
                nk_size_t const first_output = token * output_stride_floats + head_idx * depth;
                nk_f32_t const *output_row = output + first_output;
                nk_f32_t const *output_gradient_row = output_gradient + first_output;
                nk_f32_t *query_gradient_row = query_gradient + token * query_gradient_stride_floats + head_idx * depth;
                nk_f32_t const log_sum_exp2 = log_sum_exp[token * head_count + head_idx] * NUMKONG_F32_LOG2E_;
                nk_f32_t row_dot = 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                    row_dot += output_gradient_row[channel_idx] * output_row[channel_idx];
                    query_gradient_row[channel_idx] = 0;
                }
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_attention_backward_row_f16_serial_(
                    (nk_byte_t const *)query_row, keys_plane, values_plane, depth, 0, key_begin, key_end, depth,
                    output_gradient_row, output_row, row_dot, log_sum_exp2, scale, scale2, query_gradient_row,
                    key_gradient + first_gradient, value_gradient + first_gradient, gradient_stride_floats);
            }
        }
    }
}

/** One query row's gradients over keys @p key_begin up to @p key_end, whose F32 rows start at key
 *  @p first_key, @p row_values apart. */
NUMKONG_INLINE void nk_attention_backward_row_e4m3_serial_(
    nk_byte_t const *query_row, nk_f32_t const *keys, nk_f32_t const *values, nk_size_t row_values, nk_size_t first_key,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t depth, nk_f32_t const *output_gradient_row,
    nk_f32_t const *output_row, nk_f32_t row_dot, nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
    nk_f32_t *query_gradient_row, nk_f32_t *key_gradients, nk_f32_t *value_gradients,
    nk_size_t gradient_stride_floats) {
    for (nk_size_t position_index = key_begin; position_index < key_end; position_index++) {
        nk_f32_t const *key_row = keys + (position_index - first_key) * row_values;
        nk_f32_t const *value_row = values + (position_index - first_key) * row_values;
        nk_f32_t score = 0, weight_gradient = 0;
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
            score += nk_attention_load_e4m3_serial_(query_row + channel_index * sizeof(nk_e4m3_t)) *
                     key_row[channel_index];
            weight_gradient += output_gradient_row[channel_index] * value_row[channel_index];
        }
        nk_f32_t const weight = nk_f32_exp2_serial_(score * scale2 - log_sum_exp2);
        nk_f32_t score_gradient = weight * (weight_gradient - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
                nk_f32_t const term = nk_attention_backward_centered_serial_(output_gradient_row[channel_index],
                                                                             value_row[channel_index], 0,
                                                                             output_row[channel_index], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
                nk_f32_t const term = nk_attention_backward_centered_serial_(output_gradient_row[channel_index],
                                                                             value_row[channel_index], 0,
                                                                             output_row[channel_index], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t *key_gradient_row = key_gradients + position_index * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_index * gradient_stride_floats;
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index++) {
            value_gradient_row[channel_index] += weight * output_gradient_row[channel_index];
            query_gradient_row[channel_index] += score_gradient * key_row[channel_index];
            key_gradient_row[channel_index] += score_gradient * nk_attention_load_e4m3_serial_(
                                                                    query_row + channel_index * sizeof(nk_e4m3_t));
        }
    }
}

/**
 *  @brief E4M3 attention backward: per (segment, kv_head) task, the gradients of exact softmax
 *      attention, recomputing every weight from its row's log-sum-exp.
 *
 *  Zeroes the task's key and value gradient rows, then walks the query heads sharing the KV head
 *  and their rows in order, so the sums run the same way on every call. Each row takes D = dO · O,
 *  and each visible key P = 2^(score · scale₂ − lse₂) and dV += P · dO, then adds dS · K to dQ and
 *  dS · Q to dK for the score gradient dS = P · (dO · V − D) · scale.
 */
NUMKONG_INLINE void nk_attention_backward_e4m3_serial_(
    nk_e4m3_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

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
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        nk_size_t const position_count = key_lengths[segment_idx];
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const row_count = query_offsets[segment_idx + 1] - query_offsets[segment_idx];
        nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
        nk_size_t const plane_floats = slot_positions * depth;
        nk_f32_t const *keys_plane = (nk_f32_t const *)(payload_base + payload_offsets[segment_idx]) +
                                     key_value_head_idx * plane_floats;
        nk_f32_t const *values_plane = keys_plane + key_value_head_count * plane_floats;
        nk_size_t const first_gradient = key_offsets[segment_idx] * gradient_stride_floats + key_value_head_idx * depth;
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++)
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                key_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
                value_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
            }

        nk_size_t const head_end = (key_value_head_idx + 1) * head_group_size;
        for (nk_size_t head_idx = key_value_head_idx * head_group_size; head_idx < head_end; head_idx++) {
            for (nk_size_t row_idx = 0; row_idx < row_count; row_idx++) {
                nk_size_t const token = query_offsets[segment_idx] + row_idx;
                char const *query_row = (char const *)queries + token * query_stride +
                                        head_idx * depth * sizeof(nk_e4m3_t);
                nk_size_t const first_output = token * output_stride_floats + head_idx * depth;
                nk_f32_t const *output_row = output + first_output;
                nk_f32_t const *output_gradient_row = output_gradient + first_output;
                nk_f32_t *query_gradient_row = query_gradient + token * query_gradient_stride_floats + head_idx * depth;
                nk_f32_t const log_sum_exp2 = log_sum_exp[token * head_count + head_idx] * NUMKONG_F32_LOG2E_;
                nk_f32_t row_dot = 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                    row_dot += output_gradient_row[channel_idx] * output_row[channel_idx];
                    query_gradient_row[channel_idx] = 0;
                }
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_attention_backward_row_e4m3_serial_(
                    (nk_byte_t const *)query_row, keys_plane, values_plane, depth, 0, key_begin, key_end, depth,
                    output_gradient_row, output_row, row_dot, log_sum_exp2, scale, scale2, query_gradient_row,
                    key_gradient + first_gradient, value_gradient + first_gradient, gradient_stride_floats);
            }
        }
    }
}

/** Accumulates the gradients one NVFP4 query row contributes over the cached raw rows
 *  @p key_begin up to @p key_end of a key and value plane pair: into @p query_gradient_row,
 *  and into the key and value gradient rows @p gradient_stride_floats apart from
 *  @p key_gradients and @p value_gradients. */
NUMKONG_INLINE void nk_attention_backward_row_nvfp4_serial_(
    nk_u8_t const *query_row, nk_u8_t const *query_row_scales, nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
    nk_size_t row_bytes, nk_size_t key_begin, nk_size_t key_end, nk_size_t depth, nk_f32_t const *output_gradient_row,
    nk_f32_t const *output_row, nk_f32_t row_dot, nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
    nk_i32_t exponent, nk_f32_t query_tensor_scale, nk_f32_t value_tensor_scale, nk_f32_t *query_gradient_row,
    nk_f32_t *key_gradients, nk_f32_t *value_gradients, nk_size_t gradient_stride_floats) {
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_u8_t const *key_row = keys_plane + position_idx * row_bytes;
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        nk_f32_t score = 0, weight_gradient = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            score += nk_attention_load_nvfp4_serial_(query_row, query_row_scales, channel_idx) *
                     nk_attention_load_nvfp4_serial_(key_row, key_row + depth / 2, channel_idx);
            weight_gradient += output_gradient_row[channel_idx] *
                               nk_attention_load_nvfp4_serial_(value_row, value_row + depth / 2, channel_idx);
        }
        nk_f32_t const weight = nk_f32_exp2_serial_(nk_scale_f32_serial_(score * scale2, exponent) - log_sum_exp2);
        nk_f32_t score_gradient = weight * (weight_gradient * value_tensor_scale - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_load_nvfp4_serial_(value_row, value_row + depth / 2, channel_idx) *
                                       value_tensor_scale;
                nk_f32_t const term = nk_attention_backward_centered_serial_(output_gradient_row[channel_idx], value, 0,
                                                                             output_row[channel_idx], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_load_nvfp4_serial_(value_row, value_row + depth / 2, channel_idx) *
                                       value_tensor_scale;
                nk_f32_t const term = nk_attention_backward_centered_serial_(output_gradient_row[channel_idx], value, 0,
                                                                             output_row[channel_idx], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t const query_score_gradient = score_gradient * query_tensor_scale;
        nk_f32_t *key_gradient_row = key_gradients + position_idx * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_idx * gradient_stride_floats;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            value_gradient_row[channel_idx] += weight * output_gradient_row[channel_idx];
            query_gradient_row[channel_idx] += score_gradient * nk_attention_load_nvfp4_serial_(
                                                                    key_row, key_row + depth / 2, channel_idx);
            key_gradient_row[channel_idx] += query_score_gradient *
                                             nk_attention_load_nvfp4_serial_(query_row, query_row_scales, channel_idx);
        }
    }
}

/** NVFP4 backward over keys @p key_begin up to @p key_end of task @p task_index,
 *  from raw rows that start at key @p key_begin, leaving out the key tensor scale
 *  @c nk_attention_backward_end_nvfp4_serial_ applies once all keys are summed. */
NUMKONG_INLINE void nk_attention_backward_keys_nvfp4_serial_(
    nk_nvfp4_cref_t const *queries, void const *key_value_packed, nk_u8_t const *keys, nk_u8_t const *values,
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 8, row_bytes = depth / 2 + depth / 16;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const query_tensor_scale = nk_cross_tensor_scale_serial_(queries->tensor_scale);
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(query_tensor_scale,
                                                                           header->key_tensor_scale);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_ * factor.mantissa;
    nk_size_t const position_count = key_lengths[segment_index];
    nk_size_t const row_count = query_offsets[segment_index + 1] - query_offsets[segment_index];
    nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
    nk_size_t const first_gradient = (key_offsets[segment_index] + key_begin) * gradient_stride_floats +
                                     key_value_head_index * depth;
    nk_size_t const head_end = (key_value_head_index + 1) * head_group_size;
    for (nk_size_t head_index = key_value_head_index * head_group_size; head_index < head_end; head_index++) {
        for (nk_size_t row_index = 0; row_index < row_count; row_index++) {
            nk_size_t const token = query_offsets[segment_index] + row_index;
            nk_size_t visible_begin, visible_end;
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &visible_begin,
                                        &visible_end);
            if (visible_begin < key_begin) visible_begin = key_begin;
            if (visible_end > key_end) visible_end = key_end;
            if (visible_begin >= visible_end) continue;
            nk_size_t const first_output = token * output_stride_floats + head_index * depth;
            nk_f32_t const *output_row = output + first_output;
            nk_f32_t const *output_gradient_row = output_gradient + first_output;
            nk_f32_t row_dot = 0;
            for (nk_size_t channel_index = 0; channel_index < depth; channel_index++)
                row_dot += output_gradient_row[channel_index] * output_row[channel_index];
            nk_attention_backward_row_nvfp4_serial_(
                query_codes + token * query_stride + head_index * depth / 2,
                query_scales + token * query_scales_stride + head_index * depth / 16, keys, values, row_bytes,
                visible_begin - key_begin, visible_end - key_begin, depth, output_gradient_row, output_row, row_dot,
                log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_, scale, scale2, factor.exponent,
                query_tensor_scale, header->value_tensor_scale,
                query_gradient + token * query_gradient_stride_floats + head_index * depth,
                key_gradient + first_gradient, value_gradient + first_gradient, gradient_stride_floats);
        }
    }
}

/** Applies the key tensor scale to the query gradient rows of task @p task_index, once every key
 *  range has been summed into them. */
NUMKONG_INLINE void nk_attention_backward_end_nvfp4_serial_(void const *key_value_packed, nk_f32_t *query_gradient,
                                                            nk_size_t head_count, nk_size_t depth,
                                                            nk_u32_t const *query_offsets,
                                                            nk_size_t query_gradient_stride, nk_size_t task_index) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_size_t const group_values = head_count / key_value_head_count * depth;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    for (nk_size_t token = query_offsets[segment_index]; token < query_offsets[segment_index + 1]; token++)
        for (nk_size_t channel_index = 0; channel_index < group_values; channel_index++)
            query_gradient[token * query_gradient_stride_floats + key_value_head_index * group_values +
                           channel_index] *= header->key_tensor_scale;
}

/** NVFP4 attention backward over serial's raw rows, which tiers that rearrange codes and scales
 *  restore into a workspace panel by panel. */
NUMKONG_INLINE void nk_attention_backward_nvfp4_serial_(
    nk_nvfp4_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 16 == 0);
    nk_size_t const segment_count = header->segments, row_bytes = depth / 2 + depth / 16;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const plane_bytes = nk_attention_pack_slot_serial_(key_offsets, segment_index) * row_bytes;
        nk_u8_t const *keys = payload_base + payload_offsets[segment_index] +
                              task_index % key_value_head_count * plane_bytes;
        nk_attention_backward_begin_serial_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                            depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                            task_index);
        nk_attention_backward_keys_nvfp4_serial_(
            queries, key_value_packed, keys, keys + key_value_head_count * plane_bytes, output, output_gradient,
            log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
            output_stride, query_gradient_stride, key_value_gradient_stride, scale, band, task_index, 0,
            key_lengths[segment_index]);
        nk_attention_backward_end_nvfp4_serial_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                query_gradient_stride, task_index);
    }
}

/** One query row's gradients over keys @p key_begin up to @p key_end of the planes, whose rows
 *  sit @p row_bytes apart; dK takes Q · dS before the query base. */
NUMKONG_INLINE void nk_attention_backward_row_mxfp4_serial_(
    nk_u8_t const *query_row, nk_u8_t const *query_row_scales, nk_i32_t query_base, nk_u8_t const *keys_plane,
    nk_i8_t key_exponent, nk_u8_t const *values_plane, nk_i8_t value_exponent, nk_i32_t value_base, nk_size_t row_bytes,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t depth, nk_f32_t const *output_gradient_row,
    nk_f32_t const *output_row, nk_f32_t row_dot, nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
    nk_f32_t *query_gradient_row, nk_f32_t *key_gradients, nk_f32_t *value_gradients,
    nk_size_t gradient_stride_floats) {
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_u8_t const *key_row = keys_plane + position_idx * row_bytes;
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        nk_f32_t weight_gradient = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            weight_gradient += output_gradient_row[channel_idx] *
                               nk_attention_plane_mxfp4_serial_(value_row, value_exponent, depth, channel_idx);
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp4_serial_(query_row, query_row_scales, key_row, key_exponent, depth, scale2) -
            log_sum_exp2);
        nk_f32_t score_gradient = weight * (nk_scale_f32_serial_(weight_gradient, value_base) - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp4_serial_(value_row, value_exponent, depth, channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp4_serial_(value_row, value_exponent, depth, channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t *key_gradient_row = key_gradients + position_idx * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_idx * gradient_stride_floats;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            value_gradient_row[channel_idx] += weight * output_gradient_row[channel_idx];
            query_gradient_row[channel_idx] += score_gradient * nk_attention_plane_mxfp4_serial_(key_row, key_exponent,
                                                                                                 depth, channel_idx);
            key_gradient_row[channel_idx] += nk_scale_f32_serial_(
                score_gradient * nk_attention_load_mxfp4_serial_(query_row, query_row_scales, channel_idx, query_base),
                query_base);
        }
    }
}

/** MXFP4 attention backward: @c nk_attention_backward_bf16_serial_ over the planes of
 *  @c nk_attention_pack_mxfp4_serial_. Value dots take 2 to the value plane's base, and each query
 *  gradient row sums under the key plane's base, which it applies once at the end. */
NUMKONG_INLINE void nk_attention_backward_mxfp4_serial_(
    nk_mxfp4_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth / 2) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 16, row_bytes = (depth / 2) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        nk_size_t const position_count = key_lengths[segment_idx];
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const row_count = query_offsets[segment_idx + 1] - query_offsets[segment_idx];
        nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
        nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                    key_value_head_idx * slot_positions * row_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        nk_size_t const first_gradient = key_offsets[segment_idx] * gradient_stride_floats + key_value_head_idx * depth;
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++)
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                key_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
                value_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
            }

        nk_size_t const head_end = (key_value_head_idx + 1) * head_group_size;
        for (nk_size_t head_idx = key_value_head_idx * head_group_size; head_idx < head_end; head_idx++) {
            for (nk_size_t row_idx = 0; row_idx < row_count; row_idx++) {
                nk_size_t const token = query_offsets[segment_idx] + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth / 2;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                // dK takes the query row's base apart, so codes under 2¹²⁷ scales stay finite
                nk_i32_t const query_base = nk_attention_plane_base_serial_(
                    nk_attention_plane_exponent_ue8m0_(query_row_scales, depth / 32, 1, depth / 32));
                nk_size_t const first_output = token * output_stride_floats + head_idx * depth;
                nk_f32_t const *output_row = output + first_output;
                nk_f32_t const *output_gradient_row = output_gradient + first_output;
                nk_f32_t *query_gradient_row = query_gradient + token * query_gradient_stride_floats + head_idx * depth;
                nk_f32_t const log_sum_exp2 = log_sum_exp[token * head_count + head_idx] * NUMKONG_F32_LOG2E_;
                nk_f32_t row_dot = 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                    row_dot += output_gradient_row[channel_idx] * output_row[channel_idx];
                    query_gradient_row[channel_idx] = 0;
                }
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_attention_backward_row_mxfp4_serial_(
                    query_row, query_row_scales, query_base, keys_plane, key_exponent, values_plane, value_exponent,
                    value_base, row_bytes, key_begin, key_end, depth, output_gradient_row, output_row, row_dot,
                    log_sum_exp2, scale, scale2, query_gradient_row, key_gradient + first_gradient,
                    value_gradient + first_gradient, gradient_stride_floats);
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    query_gradient_row[channel_idx] = nk_scale_f32_serial_(query_gradient_row[channel_idx], key_base);
            }
        }
    }
}

/** One query row's gradients over keys @p key_begin up to @p key_end of the planes, whose rows
 *  sit @p row_bytes apart; dK takes Q · dS before the query base. */
NUMKONG_INLINE void nk_attention_backward_row_mxfp6e2m3_serial_(
    nk_u8_t const *query_row, nk_u8_t const *query_row_scales, nk_i32_t query_base, nk_u8_t const *keys_plane,
    nk_i8_t key_exponent, nk_u8_t const *values_plane, nk_i8_t value_exponent, nk_i32_t value_base, nk_size_t row_bytes,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t depth, nk_f32_t const *output_gradient_row,
    nk_f32_t const *output_row, nk_f32_t row_dot, nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
    nk_f32_t *query_gradient_row, nk_f32_t *key_gradients, nk_f32_t *value_gradients,
    nk_size_t gradient_stride_floats) {
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_u8_t const *key_row = keys_plane + position_idx * row_bytes;
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        nk_f32_t weight_gradient = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            weight_gradient += output_gradient_row[channel_idx] *
                               nk_attention_plane_mxfp6e2m3_serial_(value_row, value_exponent, depth, channel_idx);
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp6e2m3_serial_(query_row, query_row_scales, key_row, key_exponent, depth, scale2) -
            log_sum_exp2);
        nk_f32_t score_gradient = weight * (nk_scale_f32_serial_(weight_gradient, value_base) - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp6e2m3_serial_(value_row, value_exponent, depth,
                                                                            channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp6e2m3_serial_(value_row, value_exponent, depth,
                                                                            channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t *key_gradient_row = key_gradients + position_idx * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_idx * gradient_stride_floats;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            value_gradient_row[channel_idx] += weight * output_gradient_row[channel_idx];
            query_gradient_row[channel_idx] += score_gradient * nk_attention_plane_mxfp6e2m3_serial_(
                                                                    key_row, key_exponent, depth, channel_idx);
            key_gradient_row[channel_idx] += nk_scale_f32_serial_(
                score_gradient *
                    nk_attention_load_mxfp6e2m3_serial_(query_row, query_row_scales, channel_idx, query_base),
                query_base);
        }
    }
}

/** @c nk_attention_backward_mxfp4_serial_ for MXFP6 E2M3. */
NUMKONG_INLINE void nk_attention_backward_mxfp6e2m3_serial_(
    nk_mxfp6e2m3_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32, row_bytes = (depth) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        nk_size_t const position_count = key_lengths[segment_idx];
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const row_count = query_offsets[segment_idx + 1] - query_offsets[segment_idx];
        nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
        nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                    key_value_head_idx * slot_positions * row_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        nk_size_t const first_gradient = key_offsets[segment_idx] * gradient_stride_floats + key_value_head_idx * depth;
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++)
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                key_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
                value_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
            }

        nk_size_t const head_end = (key_value_head_idx + 1) * head_group_size;
        for (nk_size_t head_idx = key_value_head_idx * head_group_size; head_idx < head_end; head_idx++) {
            for (nk_size_t row_idx = 0; row_idx < row_count; row_idx++) {
                nk_size_t const token = query_offsets[segment_idx] + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                // dK takes the query row's base apart, so codes under 2¹²⁷ scales stay finite
                nk_i32_t const query_base = nk_attention_plane_base_serial_(
                    nk_attention_plane_exponent_ue8m0_(query_row_scales, depth / 32, 1, depth / 32));
                nk_size_t const first_output = token * output_stride_floats + head_idx * depth;
                nk_f32_t const *output_row = output + first_output;
                nk_f32_t const *output_gradient_row = output_gradient + first_output;
                nk_f32_t *query_gradient_row = query_gradient + token * query_gradient_stride_floats + head_idx * depth;
                nk_f32_t const log_sum_exp2 = log_sum_exp[token * head_count + head_idx] * NUMKONG_F32_LOG2E_;
                nk_f32_t row_dot = 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                    row_dot += output_gradient_row[channel_idx] * output_row[channel_idx];
                    query_gradient_row[channel_idx] = 0;
                }
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_attention_backward_row_mxfp6e2m3_serial_(
                    query_row, query_row_scales, query_base, keys_plane, key_exponent, values_plane, value_exponent,
                    value_base, row_bytes, key_begin, key_end, depth, output_gradient_row, output_row, row_dot,
                    log_sum_exp2, scale, scale2, query_gradient_row, key_gradient + first_gradient,
                    value_gradient + first_gradient, gradient_stride_floats);
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    query_gradient_row[channel_idx] = nk_scale_f32_serial_(query_gradient_row[channel_idx], key_base);
            }
        }
    }
}

/** One query row's gradients over keys @p key_begin up to @p key_end of the planes, whose rows
 *  sit @p row_bytes apart; dK takes Q · dS before the query base. */
NUMKONG_INLINE void nk_attention_backward_row_mxfp6e3m2_serial_(
    nk_u8_t const *query_row, nk_u8_t const *query_row_scales, nk_i32_t query_base, nk_u8_t const *keys_plane,
    nk_i8_t key_exponent, nk_u8_t const *values_plane, nk_i8_t value_exponent, nk_i32_t value_base, nk_size_t row_bytes,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t depth, nk_f32_t const *output_gradient_row,
    nk_f32_t const *output_row, nk_f32_t row_dot, nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
    nk_f32_t *query_gradient_row, nk_f32_t *key_gradients, nk_f32_t *value_gradients,
    nk_size_t gradient_stride_floats) {
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_u8_t const *key_row = keys_plane + position_idx * row_bytes;
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        nk_f32_t weight_gradient = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            weight_gradient += output_gradient_row[channel_idx] *
                               nk_attention_plane_mxfp6e3m2_serial_(value_row, value_exponent, depth, channel_idx);
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp6e3m2_serial_(query_row, query_row_scales, key_row, key_exponent, depth, scale2) -
            log_sum_exp2);
        nk_f32_t score_gradient = weight * (nk_scale_f32_serial_(weight_gradient, value_base) - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp6e3m2_serial_(value_row, value_exponent, depth,
                                                                            channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp6e3m2_serial_(value_row, value_exponent, depth,
                                                                            channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t *key_gradient_row = key_gradients + position_idx * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_idx * gradient_stride_floats;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            value_gradient_row[channel_idx] += weight * output_gradient_row[channel_idx];
            query_gradient_row[channel_idx] += score_gradient * nk_attention_plane_mxfp6e3m2_serial_(
                                                                    key_row, key_exponent, depth, channel_idx);
            key_gradient_row[channel_idx] += nk_scale_f32_serial_(
                score_gradient *
                    nk_attention_load_mxfp6e3m2_serial_(query_row, query_row_scales, channel_idx, query_base),
                query_base);
        }
    }
}

/** @c nk_attention_backward_mxfp4_serial_ for MXFP6 E3M2. */
NUMKONG_INLINE void nk_attention_backward_mxfp6e3m2_serial_(
    nk_mxfp6e3m2_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32, row_bytes = (depth) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        nk_size_t const position_count = key_lengths[segment_idx];
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const row_count = query_offsets[segment_idx + 1] - query_offsets[segment_idx];
        nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
        nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                    key_value_head_idx * slot_positions * row_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        nk_size_t const first_gradient = key_offsets[segment_idx] * gradient_stride_floats + key_value_head_idx * depth;
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++)
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                key_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
                value_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
            }

        nk_size_t const head_end = (key_value_head_idx + 1) * head_group_size;
        for (nk_size_t head_idx = key_value_head_idx * head_group_size; head_idx < head_end; head_idx++) {
            for (nk_size_t row_idx = 0; row_idx < row_count; row_idx++) {
                nk_size_t const token = query_offsets[segment_idx] + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                // dK takes the query row's base apart, so codes under 2¹²⁷ scales stay finite
                nk_i32_t const query_base = nk_attention_plane_base_serial_(
                    nk_attention_plane_exponent_ue8m0_(query_row_scales, depth / 32, 1, depth / 32));
                nk_size_t const first_output = token * output_stride_floats + head_idx * depth;
                nk_f32_t const *output_row = output + first_output;
                nk_f32_t const *output_gradient_row = output_gradient + first_output;
                nk_f32_t *query_gradient_row = query_gradient + token * query_gradient_stride_floats + head_idx * depth;
                nk_f32_t const log_sum_exp2 = log_sum_exp[token * head_count + head_idx] * NUMKONG_F32_LOG2E_;
                nk_f32_t row_dot = 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                    row_dot += output_gradient_row[channel_idx] * output_row[channel_idx];
                    query_gradient_row[channel_idx] = 0;
                }
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_attention_backward_row_mxfp6e3m2_serial_(
                    query_row, query_row_scales, query_base, keys_plane, key_exponent, values_plane, value_exponent,
                    value_base, row_bytes, key_begin, key_end, depth, output_gradient_row, output_row, row_dot,
                    log_sum_exp2, scale, scale2, query_gradient_row, key_gradient + first_gradient,
                    value_gradient + first_gradient, gradient_stride_floats);
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    query_gradient_row[channel_idx] = nk_scale_f32_serial_(query_gradient_row[channel_idx], key_base);
            }
        }
    }
}

/** One query row's gradients over keys @p key_begin up to @p key_end of the planes, whose rows
 *  sit @p row_bytes apart; dK takes Q · dS before the query base. */
NUMKONG_INLINE void nk_attention_backward_row_mxfp8e4m3_serial_(
    nk_u8_t const *query_row, nk_u8_t const *query_row_scales, nk_i32_t query_base, nk_u8_t const *keys_plane,
    nk_i8_t key_exponent, nk_u8_t const *values_plane, nk_i8_t value_exponent, nk_i32_t value_base, nk_size_t row_bytes,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t depth, nk_f32_t const *output_gradient_row,
    nk_f32_t const *output_row, nk_f32_t row_dot, nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
    nk_f32_t *query_gradient_row, nk_f32_t *key_gradients, nk_f32_t *value_gradients,
    nk_size_t gradient_stride_floats) {
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_u8_t const *key_row = keys_plane + position_idx * row_bytes;
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        nk_f32_t weight_gradient = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            weight_gradient += output_gradient_row[channel_idx] *
                               nk_attention_plane_mxfp8e4m3_serial_(value_row, value_exponent, depth, channel_idx);
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp8e4m3_serial_(query_row, query_row_scales, key_row, key_exponent, depth, scale2) -
            log_sum_exp2);
        nk_f32_t score_gradient = weight * (nk_scale_f32_serial_(weight_gradient, value_base) - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp8e4m3_serial_(value_row, value_exponent, depth,
                                                                            channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp8e4m3_serial_(value_row, value_exponent, depth,
                                                                            channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t *key_gradient_row = key_gradients + position_idx * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_idx * gradient_stride_floats;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            value_gradient_row[channel_idx] += weight * output_gradient_row[channel_idx];
            query_gradient_row[channel_idx] += score_gradient * nk_attention_plane_mxfp8e4m3_serial_(
                                                                    key_row, key_exponent, depth, channel_idx);
            key_gradient_row[channel_idx] += nk_scale_f32_serial_(
                score_gradient *
                    nk_attention_load_mxfp8e4m3_serial_(query_row, query_row_scales, channel_idx, query_base),
                query_base);
        }
    }
}

/** @c nk_attention_backward_mxfp4_serial_ for MXFP8 E4M3. */
NUMKONG_INLINE void nk_attention_backward_mxfp8e4m3_serial_(
    nk_mxfp8e4m3_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32, row_bytes = (depth) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        nk_size_t const position_count = key_lengths[segment_idx];
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const row_count = query_offsets[segment_idx + 1] - query_offsets[segment_idx];
        nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
        nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                    key_value_head_idx * slot_positions * row_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        nk_size_t const first_gradient = key_offsets[segment_idx] * gradient_stride_floats + key_value_head_idx * depth;
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++)
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                key_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
                value_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
            }

        nk_size_t const head_end = (key_value_head_idx + 1) * head_group_size;
        for (nk_size_t head_idx = key_value_head_idx * head_group_size; head_idx < head_end; head_idx++) {
            for (nk_size_t row_idx = 0; row_idx < row_count; row_idx++) {
                nk_size_t const token = query_offsets[segment_idx] + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                // dK takes the query row's base apart, so codes under 2¹²⁷ scales stay finite
                nk_i32_t const query_base = nk_attention_plane_base_serial_(
                    nk_attention_plane_exponent_ue8m0_(query_row_scales, depth / 32, 1, depth / 32));
                nk_size_t const first_output = token * output_stride_floats + head_idx * depth;
                nk_f32_t const *output_row = output + first_output;
                nk_f32_t const *output_gradient_row = output_gradient + first_output;
                nk_f32_t *query_gradient_row = query_gradient + token * query_gradient_stride_floats + head_idx * depth;
                nk_f32_t const log_sum_exp2 = log_sum_exp[token * head_count + head_idx] * NUMKONG_F32_LOG2E_;
                nk_f32_t row_dot = 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                    row_dot += output_gradient_row[channel_idx] * output_row[channel_idx];
                    query_gradient_row[channel_idx] = 0;
                }
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_attention_backward_row_mxfp8e4m3_serial_(
                    query_row, query_row_scales, query_base, keys_plane, key_exponent, values_plane, value_exponent,
                    value_base, row_bytes, key_begin, key_end, depth, output_gradient_row, output_row, row_dot,
                    log_sum_exp2, scale, scale2, query_gradient_row, key_gradient + first_gradient,
                    value_gradient + first_gradient, gradient_stride_floats);
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    query_gradient_row[channel_idx] = nk_scale_f32_serial_(query_gradient_row[channel_idx], key_base);
            }
        }
    }
}

/** One query row's gradients over keys @p key_begin up to @p key_end of the planes, whose rows
 *  sit @p row_bytes apart; dK takes Q · dS before the query base. */
NUMKONG_INLINE void nk_attention_backward_row_mxfp8e5m2_serial_(
    nk_u8_t const *query_row, nk_u8_t const *query_row_scales, nk_i32_t query_base, nk_u8_t const *keys_plane,
    nk_i8_t key_exponent, nk_u8_t const *values_plane, nk_i8_t value_exponent, nk_i32_t value_base, nk_size_t row_bytes,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t depth, nk_f32_t const *output_gradient_row,
    nk_f32_t const *output_row, nk_f32_t row_dot, nk_f32_t log_sum_exp2, nk_f32_t scale, nk_f32_t scale2,
    nk_f32_t *query_gradient_row, nk_f32_t *key_gradients, nk_f32_t *value_gradients,
    nk_size_t gradient_stride_floats) {
    for (nk_size_t position_idx = key_begin; position_idx < key_end; position_idx++) {
        nk_u8_t const *key_row = keys_plane + position_idx * row_bytes;
        nk_u8_t const *value_row = values_plane + position_idx * row_bytes;
        nk_f32_t weight_gradient = 0;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
            weight_gradient += output_gradient_row[channel_idx] *
                               nk_attention_plane_mxfp8e5m2_serial_(value_row, value_exponent, depth, channel_idx);
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp8e5m2_serial_(query_row, query_row_scales, key_row, key_exponent, depth, scale2) -
            log_sum_exp2);
        nk_f32_t score_gradient = weight * (nk_scale_f32_serial_(weight_gradient, value_base) - row_dot) * scale;
        if (!nk_f32_is_finite_serial_(score_gradient)) {
            nk_i32_t largest = -(1 << 30), exponent;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp8e5m2_serial_(value_row, value_exponent, depth,
                                                                            channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                largest = term != 0 && nk_f32_is_finite_serial_(term) && exponent > largest ? exponent : largest;
            }
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = largest - FLT_MAX_EXP / 2;
            nk_f32_t centered = 0, compensation = 0;
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                nk_f32_t const value = nk_attention_plane_mxfp8e5m2_serial_(value_row, value_exponent, depth,
                                                                            channel_idx);
                nk_f32_t const term = nk_attention_backward_centered_serial_(
                    output_gradient_row[channel_idx], value, value_base, output_row[channel_idx], &exponent);
                nk_f32_two_sum_serial_(&centered, &compensation, nk_scale_f32_serial_(term, exponent - base));
            }
            score_gradient = nk_attention_backward_recentered_serial_(score_gradient, centered + compensation, base,
                                                                      weight, scale);
        }
        nk_f32_t *key_gradient_row = key_gradients + position_idx * gradient_stride_floats;
        nk_f32_t *value_gradient_row = value_gradients + position_idx * gradient_stride_floats;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
            value_gradient_row[channel_idx] += weight * output_gradient_row[channel_idx];
            query_gradient_row[channel_idx] += score_gradient * nk_attention_plane_mxfp8e5m2_serial_(
                                                                    key_row, key_exponent, depth, channel_idx);
            key_gradient_row[channel_idx] += nk_scale_f32_serial_(
                score_gradient *
                    nk_attention_load_mxfp8e5m2_serial_(query_row, query_row_scales, channel_idx, query_base),
                query_base);
        }
    }
}

/** @c nk_attention_backward_mxfp4_serial_ for MXFP8 E5M2. */
NUMKONG_INLINE void nk_attention_backward_mxfp8e5m2_serial_(
    nk_mxfp8e5m2_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 32 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed +
                                     nk_attention_plane_exponents_offset_serial_(
                                         key_value_head_count, 1, (depth) + depth / 32, key_offsets, segment_count);
    nk_u8_t const *query_codes = (nk_u8_t const *)queries->elements, *query_scales = (nk_u8_t const *)queries->scales;
    nk_size_t const query_scales_stride = query_stride / 32, row_bytes = (depth) + depth / 32;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;

    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        nk_size_t const position_count = key_lengths[segment_idx];
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const row_count = query_offsets[segment_idx + 1] - query_offsets[segment_idx];
        nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
        nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx]) +
                                    key_value_head_idx * slot_positions * row_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * slot_positions * row_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        nk_size_t const first_gradient = key_offsets[segment_idx] * gradient_stride_floats + key_value_head_idx * depth;
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++)
            for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                key_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
                value_gradient[first_gradient + position_idx * gradient_stride_floats + channel_idx] = 0;
            }

        nk_size_t const head_end = (key_value_head_idx + 1) * head_group_size;
        for (nk_size_t head_idx = key_value_head_idx * head_group_size; head_idx < head_end; head_idx++) {
            for (nk_size_t row_idx = 0; row_idx < row_count; row_idx++) {
                nk_size_t const token = query_offsets[segment_idx] + row_idx;
                nk_u8_t const *query_row = query_codes + token * query_stride + head_idx * depth;
                nk_u8_t const *query_row_scales = query_scales + token * query_scales_stride + head_idx * depth / 32;
                // dK takes the query row's base apart, so codes under 2¹²⁷ scales stay finite
                nk_i32_t const query_base = nk_attention_plane_base_serial_(
                    nk_attention_plane_exponent_ue8m0_(query_row_scales, depth / 32, 1, depth / 32));
                nk_size_t const first_output = token * output_stride_floats + head_idx * depth;
                nk_f32_t const *output_row = output + first_output;
                nk_f32_t const *output_gradient_row = output_gradient + first_output;
                nk_f32_t *query_gradient_row = query_gradient + token * query_gradient_stride_floats + head_idx * depth;
                nk_f32_t const log_sum_exp2 = log_sum_exp[token * head_count + head_idx] * NUMKONG_F32_LOG2E_;
                nk_f32_t row_dot = 0;
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++) {
                    row_dot += output_gradient_row[channel_idx] * output_row[channel_idx];
                    query_gradient_row[channel_idx] = 0;
                }
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);
                nk_attention_backward_row_mxfp8e5m2_serial_(
                    query_row, query_row_scales, query_base, keys_plane, key_exponent, values_plane, value_exponent,
                    value_base, row_bytes, key_begin, key_end, depth, output_gradient_row, output_row, row_dot,
                    log_sum_exp2, scale, scale2, query_gradient_row, key_gradient + first_gradient,
                    value_gradient + first_gradient, gradient_stride_floats);
                for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx++)
                    query_gradient_row[channel_idx] = nk_scale_f32_serial_(query_gradient_row[channel_idx], key_base);
            }
        }
    }
}

#if NUMKONG_TARGET_SERIAL
#if NUMKONG_FAMILY_ATTENTION
#if defined(__clang__)
#pragma clang attribute push(__attribute__((noinline)), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize", "no-tree-slp-vectorize", "no-ipa-cp-clone", "no-inline")
#endif

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth * sizeof(nk_f32_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_serial(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_serial(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                   key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_bf16_t const *keys, nk_size_t key_stride,
                                                        nk_bf16_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_bf16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                     tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_bf16_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                     depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                     tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_bf16_serial_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                       key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                       output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_f16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth * sizeof(nk_f32_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_serial(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_f16_serial(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_f16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                  key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_f16_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_f16_t const *keys, nk_size_t key_stride,
                                                       nk_f16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_f16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                    tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_f16_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_f16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_f16_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                    depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                    tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_size_t token_count, nk_size_t segment_count,
                                                           nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth * sizeof(nk_f32_t));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_serial(void const *key_value_packed,
                                                              nk_size_t *key_value_head_count, nk_size_t *depth,
                                                              nk_size_t *segments, nk_u32_t const **key_offsets,
                                                              nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                   key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *append_counts, nk_size_t segment_count,
                                                        nk_e4m3_t const *keys, nk_size_t key_stride,
                                                        nk_e4m3_t const *values, nk_size_t value_stride,
                                                        void *key_value_packed, nk_size_t tasks_begin,
                                                        nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                     tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                  nk_size_t depth, nk_size_t query_token_count,
                                                                  nk_size_t keys_before, nk_size_t keys_after,
                                                                  nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                     depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                     tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_I8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_serial(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_serial(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_i8_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_i8_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                      nk_size_t value_stride, void *key_value_packed,
                                                      nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_i8_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed, tasks_begin,
                                   tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_i8_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                   depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                   tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_NVFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth / 2 + depth / 16);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_serial(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_nvfp4_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                    key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                    nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_nvfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_status_t const tensor_scales = nk_attention_append_tensor_scales_serial_(keys, values, key_value_packed);
    if (tensor_scales != nk_success_k) return tensor_scales;
    nk_attention_append_nvfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_nvfp4_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                      depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                      tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_nvfp4_serial_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                        key_gradient, value_gradient, head_count, key_value_head_count, depth,
                                        query_offsets, query_stride, output_stride, query_gradient_stride,
                                        key_value_gradient_stride, scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_size_t token_count, nk_size_t segment_count,
                                                            nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth / 2) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_serial(void const *key_value_packed,
                                                               nk_size_t *key_value_head_count, nk_size_t *depth,
                                                               nk_size_t *segments, nk_u32_t const **key_offsets,
                                                               nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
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
                                    key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                    nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                         nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                         void *key_value_packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_serial(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                   nk_size_t depth, nk_size_t query_token_count,
                                                                   nk_size_t keys_before, nk_size_t keys_after,
                                                                   nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_mxfp4_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                      depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                      tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp4_serial_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                        key_gradient, value_gradient, head_count, key_value_head_count, depth,
                                        query_offsets, query_stride, output_stride, query_gradient_stride,
                                        key_value_gradient_stride, scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_serial(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_serial(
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
                                        tasks_end, nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp6e2m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_serial(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_mxfp6e2m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp6e2m3_serial_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, key_value_head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride,
        key_value_gradient_stride, scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_serial(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_serial(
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
                                        tasks_end, nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp6e3m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_serial(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_mxfp6e3m2_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp6e3m2_serial_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, key_value_head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride,
        key_value_gradient_stride, scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_serial(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_serial(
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
                                        tasks_end, nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp8e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_serial(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_mxfp8e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp8e4m3_serial_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, key_value_head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride,
        key_value_gradient_stride, scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, (depth) + depth / 32) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_serial(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_serial(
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
                                        tasks_end, nk_cap_serial_k);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_serial(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                             nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_serial_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_mxfp8e5m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_serial(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_mxfp8e5m2_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_serial(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_serial_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_mxfp8e5m2_serial_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, key_value_head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride,
        key_value_gradient_stride, scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

/** RoPE, the NeoX split-half rotary position embedding. Each row, a token @c x_stride bytes long,
 *  holds @c head_count heads of an even @c depth channels. Every pair @c i rotates channel @c i
 *  against its split-half partner i + depth / 2 by the per-token angle from the
 *  @b [rows,depth/2] cosine and sine grids, where row @c r starts at r × depth / 2 and is shared
 *  across heads, exactly a complex multiply by (cos, sin). The whole head is written, so the output
 *  @c y, @c y_stride bytes per row, may alias @c x for in-place rotation, and the caller bakes
 *  position lookup and M-RoPE axis assignment into the grids. */
#define nk_define_attention_rope_(input_type, load_and_convert, convert_and_store)                                     \
    NUMKONG_API nk_status_t nk_attention_rope_##input_type##_serial(                                                   \
        nk_##input_type##_t const *x, nk_f32_t const *cos, nk_f32_t const *sin, nk_##input_type##_t *y,                \
        nk_size_t rows, nk_size_t head_count, nk_size_t depth, nk_size_t x_stride, nk_size_t y_stride,                 \
        nk_stream_t stream) {                                                                                          \
        if (stream) return nk_device_memory_mismatch_k;                                                                \
        nk_assert_(depth % 2 == 0);                                                                                    \
        nk_size_t const half_depth = depth / 2;                                                                        \
        for (nk_size_t r = 0; r != rows; ++r) {                                                                        \
            nk_f32_t const *cos_row = cos + r * half_depth;                                                            \
            nk_f32_t const *sin_row = sin + r * half_depth;                                                            \
            nk_##input_type##_t const *x_row = (nk_##input_type##_t const *)((unsigned char const *)x + r * x_stride); \
            nk_##input_type##_t *y_row = (nk_##input_type##_t *)((unsigned char *)y + r * y_stride);                   \
            for (nk_size_t h = 0; h != head_count; ++h) {                                                              \
                nk_##input_type##_t const *x_base = x_row + h * depth;                                                 \
                nk_##input_type##_t *y_base = y_row + h * depth;                                                       \
                for (nk_size_t i = 0; i != half_depth; ++i) {                                                          \
                    nk_f32_t low, high;                                                                                \
                    load_and_convert(x_base + i, &low);                                                                \
                    load_and_convert(x_base + i + half_depth, &high);                                                  \
                    nk_f32_t cosine = cos_row[i], sine = sin_row[i];                                                   \
                    nk_f32_t rotated_low = low * cosine - high * sine;                                                 \
                    nk_f32_t rotated_high = low * sine + high * cosine;                                                \
                    convert_and_store(&rotated_low, y_base + i);                                                       \
                    convert_and_store(&rotated_high, y_base + i + half_depth);                                         \
                }                                                                                                      \
            }                                                                                                          \
        }                                                                                                              \
        return nk_success_k;                                                                                           \
    }

#if NUMKONG_DTYPE_E4M3
nk_define_attention_rope_(e4m3, nk_e4m3_to_f32_serial_, nk_f32_to_e4m3_serial_)
#endif
#if NUMKONG_DTYPE_BF16
nk_define_attention_rope_(bf16, nk_bf16_to_f32_serial_, nk_f32_to_bf16_serial_)
#endif
#if NUMKONG_DTYPE_F32
nk_define_attention_rope_(f32, nk_assign_from_to_, nk_assign_from_to_)
#endif
#undef nk_define_attention_rope_

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#endif // NUMKONG_FAMILY_ATTENTION
#endif // NUMKONG_TARGET_SERIAL

#if defined(__GNUC__) && !defined(__clang__) && NUMKONG_ARCH_ARM64_
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ATTENTION_SERIAL_H
