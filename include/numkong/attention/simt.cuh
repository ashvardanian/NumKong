/**
 *  @file include/numkong/attention/simt.cuh
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Ragged attention and rotary embeddings on the SIMT cores of every CUDA and ROCm device.
 *
 *  @sa c/numkong/attention.h
 *  @sa include/numkong/attention/serial.h
 *
 *  The portable parts of the pack and the work scheduler, which every kernel of both vendors
 *  shares. The pack keeps the serial header and directory, with 1-byte V transposed and permuted
 *  within every 16 positions so the tensor-core kernels form MMA fragments without shuffles. Only
 *  @c pack_size reads no segment arrays on the host, so the pack needs device or managed memory for
 *  the key offsets and lengths, and the kernels read the directory the pack stored.
 *
 *  Everything that scans or reduces across lanes lives in the vendor baselines, <tt>cuda.cuh</tt> and
 *  <tt>rocm.cuh</tt> beside this file: the scheduler's block scan, the directory kernel, the backward
 *  loops, and the fallback kernel, a warp or wavefront per query row making the serial kernel's
 *  two sweeps over its keys, with products in F32 and I8 scores in exact I32 like the serial ones.
 */
#ifndef NUMKONG_ATTENTION_SIMT_CUH
#define NUMKONG_ATTENTION_SIMT_CUH

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#include "numkong/simt.cuh"           // `nk_diagonal_band_tile_coverage_simt_`
#include "numkong/cast/simt.cuh"      // `nk_e2m1_nibble_to_f32_simt_`, `nk_f32_split_simt_`
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`, `nk_attention_pack_directory_size_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Configuration

enum {
    nk_attention_threads_k = 128,
    nk_attention_block_rows_k = 64,
    nk_attention_panel_k = 64,
    nk_attention_step_bytes_k = 32,
    nk_attention_pack_threads_k = 256,
    nk_attention_pack_halvings_k = 8,
};

/** Which keys a kernel lets each query row see: its whole segment, or the launch's diagonal band
 *  around the row's position. */
typedef enum {
    nk_attention_mask_none_k,
    nk_attention_mask_diagonal_band_k,
} nk_attention_mask_t;

/** Which tensor-core tile a head's depth takes: up to 128 or up to 256. Deeper heads
 *  run the SIMT fallback kernel. */
typedef enum {
    nk_attention_width_128_k,
    nk_attention_width_256_k,
} nk_attention_width_t;

/** Everything one attention launch shares, passed by value as the kernels' only argument. */
typedef struct {

    /** Query rows, [query tokens, heads × depth]. */
    unsigned char const *queries;

    /** UE4M3 block scales of NVFP4 query rows, @c query_scales_stride bytes apart, or null. */
    nk_byte_t const *query_scales;

    /** Bytes between rows of @c query_scales. */
    nk_size_t query_scales_stride;

    /** The F32 tensor scale of NVFP4 queries, null reading as 1. */
    nk_f32_t const *query_tensor_scale;

    /** The packed buffer, header first. */
    unsigned char const *packed;

    /** F32 output rows, [query tokens, heads × depth]. */
    nk_f32_t *output;

    /** Natural log-sum-exp per query token and head, [query tokens, heads], or null. */
    nk_f32_t *log_sum_exp;

    /** First query row of each segment, with segments + 1 entries. */
    nk_u32_t const *query_offsets;

    /** Query rows the call addresses, <tt>query_offsets[segments]</tt>. */
    nk_size_t query_token_count;

    /** Query heads. */
    nk_size_t head_count;

    /** K and V heads. */
    nk_size_t key_value_head_count;

    /** Elements per head. */
    nk_size_t depth;

    /** Bytes between query rows. */
    nk_size_t query_stride;

    /** Bytes between output rows. */
    nk_size_t output_stride;

    /** Keys each query row sees around its position. */
    nk_diagonal_band_t band;

    /** First task of the window over query tokens × heads. */
    nk_size_t tasks_begin;

    /** One past the last task of the window, clipped on the device. */
    nk_size_t tasks_end;

    /** Score multiplier in base 2, scale · log₂e. */
    nk_f32_t scale2;

    /** Undoes the power of two that converting Q and K puts on scores, or 1. */
    nk_f32_t score_scale;

    /** Undoes the power of two that converting V puts on the output, or 1. */
    nk_f32_t output_scale;

    /** K panel in shared memory, per @c nk_attention_split_t. */
    nk_u32_t key_offset[2];

    /** V panel in shared memory, per @c nk_attention_split_t. */
    nk_u32_t value_offset[2];

    /** Staged Q rows in shared memory, per @c nk_attention_split_t. */
    nk_u32_t query_offset[2];
} nk_attention_arguments_t;

/** Walks the work items of a task window, one chunk of segments' item counts at a time. */
typedef struct {

    /** First query row of each segment. */
    nk_u32_t const *query_offsets;

    /** Query heads per segment. */
    nk_size_t head_count;

    /** Query heads per K and V head. */
    nk_size_t group_heads;

    /** First task of the window, clipped to the grid. */
    nk_size_t tasks_begin;

    /** One past the last task, clipped to the grid. */
    nk_size_t tasks_end;

    /** One past the last segment the window touches. */
    nk_size_t segment_end;

    /** First segment of the chunk whose prefix sits in shared memory. */
    nk_size_t chunk_first;

    /** Items in the segments before the chunk. */
    nk_size_t items_before;
} nk_attention_schedule_t;

/** One work item: a block of rows, each row being query × heads_selected + head, of one segment
 *  against one K and V head, every query head of the group selected. */
typedef struct {

    /** Segment index. */
    nk_size_t segment;

    /** K and V head. */
    nk_size_t key_value_head;

    /** First query head, counted within the segment. */
    nk_size_t head_first;

    /** Query heads the rows cycle through. */
    nk_size_t heads_selected;

    /** First row of the item: where its block of the segment's rows starts, or the window does. */
    nk_size_t row_first;

    /** Rows of the item. */
    nk_size_t row_count;

    /** Query token of the segment's first query. */
    nk_size_t query_first;

    /** Queries of the segment, which align to the end of its keys. */
    nk_size_t query_count;
} nk_attention_work_t;

#pragma endregion Configuration

#pragma region Fragments

NUMKONG_DEVICE nk_f32_t nk_attention_negative_infinity_simt_(void) { return __int_as_float(0xFF800000); }

/** Slot of @p position in a transposed V: within every 16, position <tt>2t + 8h + e</tt> sits at
 *  <tt>4t + 2h + e</tt>. */
NUMKONG_DEVICE nk_size_t nk_attention_slot_simt_(nk_size_t position) {
    return (position & ~(nk_size_t)15) | ((position & 6) << 1) | ((position & 8) >> 2) | (position & 1);
}

/** Position held by @p slot of a transposed V, inverting @c nk_attention_slot_simt_. */
NUMKONG_DEVICE nk_size_t nk_attention_slot_position_simt_(nk_size_t slot) {
    return (slot & ~(nk_size_t)15) | ((slot & 12) >> 1) | ((slot & 2) << 2) | (slot & 1);
}

/** How far decode unit @p unit rotates its 4 V rows inside their quarter, so a store phase writes 8
 *  swizzled chunks and a code load reads 8 banks. */
NUMKONG_DEVICE unsigned nk_attention_decoded_rows_rotation_simt_(unsigned unit) {
    return ((unit >> 1) & 3) ^ ((unit >> 2) & 1);
}

#pragma endregion Fragments

#pragma region Diagonal Band

/** Writes the keys of a segment of @p key_count that rows @p first_row to @p last_row see together,
 *  one range as both ends of a row's keys only grow with the row: from the first row seeing any to
 *  the last row. */
NUMKONG_DEVICE void nk_attention_rows_keys_simt_(nk_diagonal_band_t band, nk_i64_t first_row, nk_i64_t last_row,
                                                 nk_size_t key_count, nk_size_t *key_begin, nk_size_t *key_end) {
    // Rows above −superdiagonals see no key.
    nk_i64_t const first_seeing = first_row < 0 && band.superdiagonals < (nk_size_t)-first_row
                                      ? -(nk_i64_t)band.superdiagonals
                                      : first_row;
    nk_size_t unused;
    nk_diagonal_band_row_range_simt_(band, first_seeing, key_count, key_begin, &unused);
    nk_diagonal_band_row_range_simt_(band, last_row, key_count, &unused, key_end);
}

/** @c nk_diagonal_band_tile_coverage_simt_ of @p rows rows from @p row by the @p tile_keys keys
 *  from @p first_key of a segment of @p key_count, crossing wherever the tile runs past the
 *  segment's last key. */
NUMKONG_DEVICE nk_diagonal_band_coverage_t nk_attention_tile_coverage_simt_(nk_diagonal_band_t band, nk_i64_t row,
                                                                            nk_size_t rows, nk_size_t first_key,
                                                                            nk_size_t tile_keys, nk_size_t key_count) {
    if (first_key >= key_count) return nk_diagonal_band_outside_k;
    nk_size_t const keys = key_count - first_key < tile_keys ? key_count - first_key : tile_keys;
    nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_simt_(band, row, rows, first_key, keys);
    return coverage == nk_diagonal_band_inside_k && keys < tile_keys ? nk_diagonal_band_crossing_k : coverage;
}

#pragma endregion Diagonal Band

#pragma region Schedule

/** The rows of K and V head @p key_value_head before task @p task of a segment's own grid, row
 *  query × group + head, counting heads within the group. */
NUMKONG_DEVICE nk_size_t nk_attention_group_rows_before_simt_(nk_attention_schedule_t const *schedule, nk_size_t task,
                                                              nk_size_t key_value_head) {
    nk_size_t const group = schedule->group_heads, head = task % schedule->head_count;
    nk_size_t const head_first = key_value_head * group;
    nk_size_t const heads_before = head <= head_first ? 0 : head - head_first < group ? head - head_first : group;
    return task / schedule->head_count * group + heads_before;
}

/** Writes the rows of @p segment against @p key_value_head that the window covers into @p row_begin
 *  and @p row_end: one range, as a window of query tokens × heads cuts each head group in order. */
NUMKONG_DEVICE void nk_attention_segment_rows_simt_(nk_attention_schedule_t const *schedule, nk_size_t segment,
                                                    nk_size_t key_value_head, nk_size_t *row_begin,
                                                    nk_size_t *row_end) {
    nk_size_t const grid_first = schedule->query_offsets[segment] * schedule->head_count;
    nk_size_t const grid_end = schedule->query_offsets[segment + 1] * schedule->head_count;
    nk_size_t const begin = schedule->tasks_begin > grid_first ? schedule->tasks_begin : grid_first;
    nk_size_t const end = schedule->tasks_end < grid_end ? schedule->tasks_end : grid_end;
    *row_begin = *row_end = 0;
    if (begin >= end) return;
    *row_begin = nk_attention_group_rows_before_simt_(schedule, begin - grid_first, key_value_head);
    *row_end = nk_attention_group_rows_before_simt_(schedule, end - grid_first, key_value_head);
}

/** Whether the window covers every task of @p segment, which then cuts every head group alike. */
NUMKONG_DEVICE int nk_attention_segment_whole_simt_(nk_attention_schedule_t const *schedule, nk_size_t segment) {
    return schedule->tasks_begin <= schedule->query_offsets[segment] * schedule->head_count &&
           schedule->query_offsets[segment + 1] * schedule->head_count <= schedule->tasks_end;
}

/** Items of up to @p rows rows that @p segment splits into in the window, one K and V head each,
 *  cut at multiples of @p rows of the segment's grid so every window tiles a row alike. */
NUMKONG_DEVICE nk_size_t nk_attention_segment_items_simt_(nk_attention_schedule_t const *schedule, nk_size_t segment,
                                                          nk_size_t rows) {
    if (segment >= schedule->segment_end) return 0;
    nk_size_t const key_value_heads = schedule->head_count / schedule->group_heads;
    nk_size_t const queries = schedule->query_offsets[segment + 1] - schedule->query_offsets[segment];
    if (nk_attention_segment_whole_simt_(schedule, segment))
        return key_value_heads * nk_size_divide_round_up_(queries * schedule->group_heads, rows);
    nk_size_t items = 0;
    for (nk_size_t key_value_head = 0; key_value_head < key_value_heads; ++key_value_head) {
        nk_size_t row_begin, row_end;
        nk_attention_segment_rows_simt_(schedule, segment, key_value_head, &row_begin, &row_end);
        if (row_begin < row_end) items += nk_size_divide_round_up_(row_end, rows) - row_begin / rows;
    }
    return items;
}

/** Decodes item @p index of @p segment, of up to @p rows rows, into @p work. */
NUMKONG_DEVICE void nk_attention_segment_work_simt_(nk_attention_schedule_t const *schedule, nk_size_t segment,
                                                    nk_size_t index, nk_size_t rows, nk_attention_work_t *work) {
    nk_size_t key_value_head = 0, row_begin = 0, row_end = 0, block_first = 0;
    if (nk_attention_segment_whole_simt_(schedule, segment)) {
        row_end = (schedule->query_offsets[segment + 1] - schedule->query_offsets[segment]) * schedule->group_heads;
        nk_size_t const blocks = nk_size_divide_round_up_(row_end, rows);
        key_value_head = index / blocks, index %= blocks;
    }
    else
        for (;; ++key_value_head) {
            nk_attention_segment_rows_simt_(schedule, segment, key_value_head, &row_begin, &row_end);
            if (row_begin == row_end) continue;
            block_first = row_begin / rows;
            nk_size_t const blocks = nk_size_divide_round_up_(row_end, rows) - block_first;
            if (index < blocks) break;
            index -= blocks;
        }
    nk_size_t const block_begin = (block_first + index) * rows;
    work->segment = segment;
    work->key_value_head = key_value_head;
    work->head_first = key_value_head * schedule->group_heads;
    work->heads_selected = schedule->group_heads;
    work->row_first = block_begin > row_begin ? block_begin : row_begin;
    work->row_count = (block_begin + rows < row_end ? block_begin + rows : row_end) - work->row_first;
    work->query_first = schedule->query_offsets[segment];
    work->query_count = schedule->query_offsets[segment + 1] - work->query_first;
}

/** Reads the header, returning 0 when it disagrees with the arguments or the window is empty, and
 *  clips the window to the pack's query tokens × heads, starting at the first segment. */
NUMKONG_DEVICE int nk_attention_schedule_init_simt_(nk_attention_arguments_t const *arguments,
                                                    nk_attention_schedule_t *schedule) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)arguments->packed;
    if (header->depth != arguments->depth || header->key_value_head_count != arguments->key_value_head_count) return 0;
    nk_size_t const segments = header->segments, heads = arguments->head_count;
    nk_u32_t const *query_offsets = arguments->query_offsets;
    nk_size_t const grid_begin = query_offsets[0] * heads, grid_end = query_offsets[segments] * heads;
    schedule->tasks_begin = arguments->tasks_begin > grid_begin ? arguments->tasks_begin : grid_begin;
    schedule->tasks_end = arguments->tasks_end < grid_end ? arguments->tasks_end : grid_end;
    if (schedule->tasks_begin >= schedule->tasks_end) return 0;
    schedule->query_offsets = query_offsets;
    schedule->head_count = heads;
    schedule->group_heads = heads / arguments->key_value_head_count;
    schedule->chunk_first = nk_attention_segment_of_serial_(query_offsets, segments, schedule->tasks_begin / heads);
    schedule->segment_end =
        nk_attention_segment_of_serial_(query_offsets, segments, (schedule->tasks_end - 1) / heads) + 1;
    schedule->items_before = 0;
    return 1;
}

/** Bytes from the start of a pack of @p segment_count segments to its payload: the header and
 *  directory, rounded up to whole @p row_bytes rows, so one tensor map at the start reaches every
 *  row of every plane. */
NUMKONG_CONSTEXPR nk_size_t nk_attention_payload_offset_simt_(nk_size_t segment_count, nk_size_t row_bytes) {
    nk_size_t const directory_bytes = nk_size_round_up_to_multiple_(
        segment_count * sizeof(nk_u64_t) + (2 * segment_count + 1) * sizeof(nk_u32_t), 64);
    return nk_size_round_up_to_multiple_(sizeof(nk_attention_packed_header_t) + directory_bytes, row_bytes);
}

/** K plane of the work item's head, sized by its slot; its V plane follows @c key_value_head_count
 *  planes later. */
NUMKONG_DEVICE unsigned char const *nk_attention_keys_plane_simt_(nk_attention_arguments_t const *arguments,
                                                                  nk_attention_work_t const *work, nk_size_t row_bytes,
                                                                  nk_size_t *length, nk_size_t *plane_bytes) {
    nk_size_t const segments = ((nk_attention_packed_header_t const *)arguments->packed)->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(arguments->packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(arguments->packed, segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(arguments->packed, segments);
    *length = key_lengths[work->segment];
    *plane_bytes = nk_size_round_up_to_multiple_(nk_attention_pack_slot_serial_(key_offsets, work->segment),
                                                 nk_attention_panel_k) *
                   row_bytes;
    return arguments->packed + nk_attention_payload_offset_simt_(segments, row_bytes) + payload_offsets[work->segment] +
           work->key_value_head * *plane_bytes;
}

/** The query row of row @p local of the work item, of @p element_bytes per element. */
NUMKONG_DEVICE unsigned char const *nk_attention_query_row_simt_(nk_attention_arguments_t const *arguments,
                                                                 nk_attention_work_t const *work, nk_size_t local,
                                                                 nk_size_t element_bytes) {
    nk_size_t const row = work->row_first + local;
    nk_size_t const query = row / work->heads_selected, head = work->head_first + row % work->heads_selected;
    return arguments->queries + (work->query_first + query) * arguments->query_stride +
           head * arguments->depth * element_bytes;
}

/** The output row of row @p local of the work item. */
NUMKONG_DEVICE nk_f32_t *nk_attention_output_row_simt_(nk_attention_arguments_t const *arguments,
                                                       nk_attention_work_t const *work, nk_size_t local) {
    nk_size_t const row = work->row_first + local;
    nk_size_t const query = row / work->heads_selected, head = work->head_first + row % work->heads_selected;
    return (nk_f32_t *)((unsigned char *)arguments->output + (work->query_first + query) * arguments->output_stride) +
           head * arguments->depth;
}

/** The signed band row of row @p local of the work item, its query aligned to the end of the
 *  segment's @p length keys. */
NUMKONG_DEVICE nk_i64_t nk_attention_row_position_simt_(nk_attention_work_t const *work, nk_size_t local,
                                                        nk_size_t length) {
    return (nk_i64_t)((work->row_first + local) / work->heads_selected + length) - (nk_i64_t)work->query_count;
}

/** The band a kernel of @p mask applies: the launch's, or one reaching every key, which the
 *  compiler folds away. */
NUMKONG_DEVICE nk_diagonal_band_t nk_attention_kernel_band_simt_(nk_attention_mask_t mask,
                                                                 nk_attention_arguments_t const *arguments) {
    nk_diagonal_band_t band = arguments->band;
    if (mask == nk_attention_mask_none_k) band.subdiagonals = band.superdiagonals = NUMKONG_SIZE_MAX;
    return band;
}

/** Where row @p local keeps its log-sum-exp, or null when the launch skips them. */
NUMKONG_DEVICE nk_f32_t *nk_attention_log_sum_exp_slot_simt_(nk_attention_arguments_t const *arguments,
                                                             nk_attention_work_t const *work, nk_size_t local) {
    if (!arguments->log_sum_exp) return NUMKONG_NULL;
    nk_size_t const row = work->row_first + local;
    nk_size_t const query = row / work->heads_selected, head = work->head_first + row % work->heads_selected;
    return arguments->log_sum_exp + (work->query_first + query) * arguments->head_count + head;
}

/** The natural log-sum-exp of a row whose base-2 scores peak at @p max2, given the @p sum of its
 *  weights relative to that peak, each @p unit for a probability of one, as U8 weights count 255
 *  and amplified E4M3 ones 256; −∞ for a row that saw no key. */
NUMKONG_DEVICE nk_f32_t nk_attention_log_sum_exp_simt_(nk_f32_t max2, nk_f32_t sum, nk_f32_t unit) {
    return sum > 0 ? (max2 + log2f(sum / unit)) * NUMKONG_F32_LN2_ : nk_attention_negative_infinity_simt_();
}

#pragma endregion Schedule

#pragma region Tile

/** Copies the first @p rows query rows of the work item, 2-byte elements, into @p queries, rows
 *  @p row_stride bytes apart, @p depth_padded elements each with zeros past the item and past the
 *  depth, @p lanes threads per row. */
NUMKONG_DEVICE void nk_attention_stage_queries_b16_simt_(nk_attention_arguments_t const *arguments,
                                                         nk_attention_work_t const *work, unsigned char *queries,
                                                         unsigned rows, unsigned row_stride, unsigned depth_padded,
                                                         unsigned lanes) {
    unsigned const lane = threadIdx.x % lanes;
    for (unsigned local = threadIdx.x / lanes; local < rows; local += nk_attention_threads_k / lanes) {
        unsigned char *destination = queries + local * row_stride;
        int const valid = local < work->row_count;
        unsigned char const *source = valid ? nk_attention_query_row_simt_(arguments, work, local, 2) : NUMKONG_NULL;
        unsigned short *destination_words = (unsigned short *)destination;
        unsigned short const *source_words = (unsigned short const *)source;
        for (unsigned element = lane; element < depth_padded; element += lanes) {
            int const inside = valid && element < arguments->depth;
            destination_words[element] = inside ? source_words[element] : (unsigned short)0;
        }
    }
}

/** The 1-byte twin of @c nk_attention_stage_queries_b16_simt_. */
NUMKONG_DEVICE void nk_attention_stage_queries_b8_simt_(nk_attention_arguments_t const *arguments,
                                                        nk_attention_work_t const *work, unsigned char *queries,
                                                        unsigned rows, unsigned row_stride, unsigned depth_padded,
                                                        unsigned lanes) {
    unsigned const lane = threadIdx.x % lanes;
    for (unsigned local = threadIdx.x / lanes; local < rows; local += nk_attention_threads_k / lanes) {
        unsigned char *destination = queries + local * row_stride;
        int const valid = local < work->row_count;
        unsigned char const *source = valid ? nk_attention_query_row_simt_(arguments, work, local, 1) : NUMKONG_NULL;
        for (unsigned element = lane; element < depth_padded; element += lanes) {
            int const inside = valid && element < arguments->depth;
            destination[element] = inside ? source[element] : (unsigned char)0;
        }
    }
}

/** One element of a BF16 K row or V element, decoded to F32. */
NUMKONG_DEVICE nk_f32_t nk_attention_decode_bf16_simt_(unsigned char const *bytes, nk_size_t index) {
    unsigned short const *words = (unsigned short const *)bytes;
    return __uint_as_float((nk_u32_t)words[index] << 16);
}

/** One element of an F16 K row or V element, decoded to F32. */
NUMKONG_DEVICE nk_f32_t nk_attention_decode_f16_simt_(unsigned char const *bytes, nk_size_t index) {
    unsigned short const *words = (unsigned short const *)bytes;
    return __half2float(__ushort_as_half(words[index]));
}

/** One element of an E4M3 K row or V element, decoded to F32 and amplified by 256. */
NUMKONG_DEVICE nk_f32_t nk_attention_decode_e4m3_simt_(unsigned char const *bytes, nk_size_t index) {
    unsigned const code = bytes[index];
    return __half2float(__ushort_as_half((unsigned short)(((code & 0x7Fu) << 7) | ((code & 0x80u) << 8)))) * 256.0f;
}

/** One element of an I8 K row or V element, an exact integer in F32. */
NUMKONG_DEVICE nk_f32_t nk_attention_decode_i8_simt_(unsigned char const *bytes, nk_size_t index) {
    return (nk_f32_t)(signed char)bytes[index];
}

/** A UE4M3 block scale @p code as F32, its sign bit ignored. */
NUMKONG_DEVICE nk_f32_t nk_attention_scale_ue4m3_simt_(unsigned code) {
    nk_e4m3_t const magnitude = (nk_e4m3_t)(code & 0x7Fu);
    nk_f32_t scale;
    nk_e4m3_to_f32_simt_(&magnitude, &scale);
    return scale;
}

/** One element of an NVFP4 K row, its E2M1 @p codes then the UE4M3 @p scales of its 16-element
 *  blocks, exact in F32. */
NUMKONG_DEVICE nk_f32_t nk_attention_decode_nvfp4_simt_(nk_byte_t const *codes, nk_byte_t const *scales,
                                                        nk_size_t index) {
    return nk_e2m1_nibble_to_f32_simt_(nk_cast_nibble_simt_(codes, index)) *
           nk_attention_scale_ue4m3_simt_(scales[index / 16]);
}

/** Element @p element of @p position in an NVFP4 V plane of @p positions_padded slots, exact in
 *  F32: a depth row of E2M1 codes per element in @c nk_attention_slot_simt_ order, two slots a
 *  byte, then a row of UE4M3 block scales per position. */
NUMKONG_DEVICE nk_f32_t nk_attention_value_nvfp4_simt_(nk_byte_t const *values_plane, nk_size_t positions_padded,
                                                       nk_size_t depth, nk_size_t position, nk_size_t element) {
    nk_byte_t const *codes = values_plane + element * (positions_padded / 2);
    nk_byte_t const *scales = values_plane + depth * (positions_padded / 2) + position * (depth / 16);
    return nk_e2m1_nibble_to_f32_simt_(nk_cast_nibble_simt_(codes, nk_attention_slot_simt_(position))) *
           nk_attention_scale_ue4m3_simt_(scales[element / 16]);
}

/** Adds @p weight times the V elements of @p position, from @p lane on, @p lanes apart, to
 *  @p output_row, decoding each as @c nk_attention_value_nvfp4_simt_ does. */
NUMKONG_DEVICE void nk_attention_add_values_nvfp4_simt_(nk_f32_t *output_row, nk_f32_t weight,
                                                        nk_byte_t const *values_plane, nk_size_t positions_padded,
                                                        nk_size_t depth, nk_size_t position, unsigned lane,
                                                        unsigned lanes) {
    for (nk_size_t element = lane; element < depth; element += lanes)
        output_row[element] = fmaf(
            weight, nk_attention_value_nvfp4_simt_(values_plane, positions_padded, depth, position, element),
            output_row[element]);
}

#pragma endregion Tile

#pragma region Pack

/** Bytes of the codes of @p values elements of @p dtype, without the block scales of a
 *  block-scaled one. */
NUMKONG_CONSTEXPR nk_size_t nk_attention_codes_bytes_simt_(nk_dtype_t dtype, nk_size_t values) {
    return values * nk_dtype_bits(nk_dtype_element(dtype)) / NUMKONG_BITS_PER_BYTE;
}

/** Bytes of a device pack's row of @p depth elements of @p dtype: its codes, then the block scales
 *  of a block-scaled one, padded to whole @c nk_attention_step_bytes_k steps. */
NUMKONG_CONSTEXPR nk_size_t nk_attention_row_bytes_simt_(nk_dtype_t dtype, nk_size_t depth) {
    return nk_size_round_up_to_multiple_(
        nk_attention_codes_bytes_simt_(dtype, depth) + nk_cross_scale_blocks_serial_(dtype, depth),
        nk_attention_step_bytes_k);
}

/** Bounds the device pack of @p token_count keys in @p segment_count segments however they split:
 *  header and directory up to the payload, then both planes of every segment and head, each
 *  padded to a whole panel. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_simt_(nk_size_t key_value_head_count, nk_size_t token_count,
                                                      nk_size_t segment_count, nk_size_t row_bytes) {
    nk_size_t const positions = token_count + segment_count * (nk_attention_panel_k - 1);
    return nk_attention_payload_offset_simt_(segment_count, row_bytes) +
           2 * key_value_head_count * positions * row_bytes;
}

/** Moves a block's cursor from segment @p segment, whose payload starts @p offset bytes in, to
 *  segment @p target, adding the payload bytes of the slots it passes as a block-wide sum, which
 *  every thread of a block of @c nk_attention_pack_threads_k threads calls in step. */
NUMKONG_DEVICE void nk_attention_pack_advance_simt_(nk_u32_t const *key_offsets, nk_size_t key_value_head_count,
                                                    nk_size_t row_bytes, nk_size_t target, nk_size_t *segment,
                                                    nk_u64_t *offset) {
    __shared__ nk_u64_t partials[nk_attention_pack_threads_k];
    if (*segment == target) return;
    nk_u64_t sum = 0;
#pragma unroll 1 // Strides the block over the segments it passes, as many as the caller asks.
    for (nk_size_t passed = *segment + threadIdx.x; passed < target; passed += blockDim.x)
        sum += nk_attention_pack_segment_bytes_serial_(nk_attention_pack_slot_serial_(key_offsets, passed),
                                                       key_value_head_count, nk_attention_panel_k, row_bytes);
    partials[threadIdx.x] = sum;
    __syncthreads();
#pragma unroll nk_attention_pack_halvings_k
    for (unsigned step = 0; step != nk_attention_pack_halvings_k; ++step) {
        unsigned const half = nk_attention_pack_threads_k >> (step + 1);
        if (threadIdx.x < half) partials[threadIdx.x] += partials[threadIdx.x + half];
        __syncthreads();
    }
    *offset += partials[0], *segment = target;
    // Every thread reads the sum before a later advance rewrites it.
    __syncthreads();
}

/** Copies the K and V planes of each @b (segment,kv_head) task of 2-byte elements, one block per
 *  task, at offsets the slots alone give, zeroing every padded element; V keeps position rows. */
NUMKONG_DEVICE void nk_attention_pack_payload_b16_simt_(unsigned char const *keys, unsigned char const *values,
                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_size_t key_stride,
                                                        nk_size_t value_stride, unsigned char *packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const depth_bytes = depth * 2;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth_bytes, nk_attention_step_bytes_k);
    nk_size_t const row_elements = row_bytes / 2, row_chunks = row_bytes / 16;
    unsigned char *payload = packed + nk_attention_payload_offset_simt_(segment_count, row_bytes);
    // Planes start on 16 bytes, so 16-byte chunks move whenever every source head row does too.
    int const chunked = (((nk_size_t)keys | (nk_size_t)values | key_stride | value_stride | depth_bytes) & 15) == 0;
    uint4 const zero = make_uint4(0, 0, 0, 0);
    nk_size_t cursor_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task = tasks_begin + blockIdx.x; task < tasks_end; task += gridDim.x) {
        nk_size_t const segment = task / key_value_head_count, head = task % key_value_head_count;
        nk_attention_pack_advance_simt_(key_offsets, key_value_head_count, row_bytes, segment, &cursor_segment,
                                        &payload_offset);
        nk_size_t const length = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment), nk_attention_panel_k);
        nk_size_t const plane_bytes = positions_padded * row_bytes;
        unsigned char *keys_plane = payload + payload_offset + head * plane_bytes;
        unsigned char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        unsigned char const *keys_first = keys + key_offsets[segment] * key_stride + head * depth_bytes;
        unsigned char const *values_first = values + key_offsets[segment] * value_stride + head * depth_bytes;
        uint4 *keys_quartets = (uint4 *)keys_plane;
        uint4 *values_quartets = (uint4 *)values_plane;
        unsigned short *keys_words = (unsigned short *)keys_plane;
        unsigned short *values_words = (unsigned short *)values_plane;
        if (chunked)
            for (nk_size_t index = threadIdx.x; index < plane_bytes / 16; index += blockDim.x) {
                nk_size_t const position = index / row_chunks, byte = index % row_chunks * 16;
                int const inside = position < length && byte < depth_bytes;
                keys_quartets[index] = inside ? *(uint4 const *)(keys_first + position * key_stride + byte) : zero;
                values_quartets[index] = inside ? *(uint4 const *)(values_first + position * value_stride + byte)
                                                : zero;
            }
        else
            for (nk_size_t index = threadIdx.x; index < positions_padded * row_elements; index += blockDim.x) {
                nk_size_t const position = index / row_elements, element = index % row_elements;
                int const inside = position < length && element < depth;
                unsigned char const *key = keys_first + position * key_stride + element * 2;
                unsigned char const *value = values_first + position * value_stride + element * 2;
                keys_words[index] = inside ? *(unsigned short const *)key : (unsigned short)0;
                values_words[index] = inside ? *(unsigned short const *)value : (unsigned short)0;
            }
    }
}

/** The 1-byte twin of @c nk_attention_pack_payload_b16_simt_: V is transposed, a depth row of
 *  positions per element. */
NUMKONG_DEVICE void nk_attention_pack_payload_b8_simt_(unsigned char const *keys, unsigned char const *values,
                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_size_t key_stride,
                                                       nk_size_t value_stride, unsigned char *packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const depth_bytes = depth * 1;
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth_bytes, nk_attention_step_bytes_k);
    nk_size_t const row_elements = row_bytes / 1, row_chunks = row_bytes / 16;
    unsigned char *payload = packed + nk_attention_payload_offset_simt_(segment_count, row_bytes);
    // Planes start on 16 bytes, so 16-byte chunks move whenever every source head row does too.
    int const chunked = (((nk_size_t)keys | (nk_size_t)values | key_stride | value_stride | depth_bytes) & 15) == 0;
    uint4 const zero = make_uint4(0, 0, 0, 0);
    nk_size_t cursor_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task = tasks_begin + blockIdx.x; task < tasks_end; task += gridDim.x) {
        nk_size_t const segment = task / key_value_head_count, head = task % key_value_head_count;
        nk_attention_pack_advance_simt_(key_offsets, key_value_head_count, row_bytes, segment, &cursor_segment,
                                        &payload_offset);
        nk_size_t const length = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment), nk_attention_panel_k);
        nk_size_t const plane_bytes = positions_padded * row_bytes;
        unsigned char *keys_plane = payload + payload_offset + head * plane_bytes;
        unsigned char *values_plane = keys_plane + key_value_head_count * plane_bytes;
        unsigned char const *keys_first = keys + key_offsets[segment] * key_stride + head * depth_bytes;
        unsigned char const *values_first = values + key_offsets[segment] * value_stride + head * depth_bytes;
        uint4 *keys_quartets = (uint4 *)keys_plane;
        if (chunked)
            for (nk_size_t index = threadIdx.x; index < plane_bytes / 16; index += blockDim.x) {
                nk_size_t const position = index / row_chunks, byte = index % row_chunks * 16;
                int const inside = position < length && byte < depth_bytes;
                keys_quartets[index] = inside ? *(uint4 const *)(keys_first + position * key_stride + byte) : zero;
            }
        else
            for (nk_size_t index = threadIdx.x; index < positions_padded * row_elements; index += blockDim.x) {
                nk_size_t const position = index / row_elements, element = index % row_elements;
                int const inside = position < length && element < depth;
                unsigned char const *key = keys_first + position * key_stride + element;
                keys_plane[index] = inside ? *key : (unsigned char)0;
            }
        for (nk_size_t index = threadIdx.x; index < row_elements * positions_padded; index += blockDim.x) {
            nk_size_t const element = index / positions_padded;
            nk_size_t const position = nk_attention_slot_position_simt_(index % positions_padded);
            values_plane[index] = position < length && element < depth ? values_first[position * value_stride + element]
                                                                       : (unsigned char)0;
        }
    }
}

/** Rows an append of @p count rows writes into a slot of @p slot rows already holding @p length:
 *  all of them, or as many as still fit. */
NUMKONG_DEVICE nk_size_t nk_attention_append_rows_simt_(nk_size_t count, nk_size_t length, nk_size_t slot) {
    return count < slot - length ? count : slot - length;
}

/** Moves a block's cursor from segment @p segment, whose new rows start at source row @p row, to
 *  segment @p target, adding the @p append_counts it passes as a block-wide sum, which every thread
 *  of a block of @c nk_attention_pack_threads_k threads calls in step. */
NUMKONG_DEVICE void nk_attention_append_advance_simt_(nk_u32_t const *append_counts, nk_size_t target,
                                                      nk_size_t *segment, nk_size_t *row) {
    __shared__ nk_size_t partials[nk_attention_pack_threads_k];
    if (*segment == target) return;
    nk_size_t sum = 0;
#pragma unroll 1 // Strides the block over the segments it passes, as many as the caller asks.
    for (nk_size_t passed = *segment + threadIdx.x; passed < target; passed += blockDim.x) sum += append_counts[passed];
    partials[threadIdx.x] = sum;
    __syncthreads();
#pragma unroll nk_attention_pack_halvings_k
    for (unsigned step = 0; step != nk_attention_pack_halvings_k; ++step) {
        unsigned const half = nk_attention_pack_threads_k >> (step + 1);
        if (threadIdx.x < half) partials[threadIdx.x] += partials[threadIdx.x + half];
        __syncthreads();
    }
    *row += partials[0], *segment = target;
    // Every thread reads the sum before a later advance rewrites it.
    __syncthreads();
}

/** Writes the rows @p append_counts adds to each @b (segment,kv_head) task of a pack of
 *  @p row_bytes rows, one block per task, past the segment's stored length and within its slot:
 *  K rows position-major, and V rows too or, with @p values_transposed, a depth row of slots per
 *  1-byte element in @c nk_attention_slot_simt_ order. The new rows sit segment after segment in
 *  @p keys and @p values, and @c nk_attention_append_finish_simt_ advances the stored lengths. */
NUMKONG_DEVICE void nk_attention_append_planes_simt_(nk_byte_t const *keys, nk_byte_t const *values,
                                                     nk_size_t key_value_head_count, nk_size_t depth_bytes,
                                                     nk_size_t row_bytes, int values_transposed,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_size_t key_stride, nk_size_t value_stride, nk_byte_t *packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(packed, segment_count);
    nk_byte_t *payload = packed + nk_attention_payload_offset_simt_(segment_count, row_bytes);
    nk_size_t cursor_segment = 0, cursor_row = 0;
#pragma unroll 1 // Grid-stride over the window's tasks, as many as the caller asks.
    for (nk_size_t task = tasks_begin + blockIdx.x; task < tasks_end; task += gridDim.x) {
        nk_size_t const segment = task / key_value_head_count, head = task % key_value_head_count;
        nk_attention_append_advance_simt_(append_counts, segment, &cursor_segment, &cursor_row);
        nk_size_t const length = key_lengths[segment], slot = nk_attention_pack_slot_serial_(key_offsets, segment);
        nk_size_t const rows = nk_attention_append_rows_simt_(append_counts[segment], length, slot);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(slot, nk_attention_panel_k);
        nk_size_t const plane_bytes = positions_padded * row_bytes;
        nk_byte_t *keys_plane = payload + payload_offsets[segment] + head * plane_bytes;
        nk_byte_t *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_byte_t const *keys_first = keys + cursor_row * key_stride + head * depth_bytes;
        nk_byte_t const *values_first = values + cursor_row * value_stride + head * depth_bytes;
#pragma unroll 1 // Bytes of the rows this task appends, as many as the caller asks.
        for (nk_size_t index = threadIdx.x; index < rows * depth_bytes; index += blockDim.x) {
            nk_size_t const row = index / depth_bytes, byte = index % depth_bytes, position = length + row;
            nk_size_t const value_index = values_transposed
                                              ? byte * positions_padded + nk_attention_slot_simt_(position)
                                              : position * row_bytes + byte;
            keys_plane[position * row_bytes + byte] = keys_first[row * key_stride + byte];
            values_plane[value_index] = values_first[row * value_stride + byte];
        }
    }
}

/** Appends 2-byte rows as @c nk_attention_pack_payload_b16_simt_ packs them, V position-major. */
NUMKONG_DEVICE void nk_attention_append_payload_b16_simt_(nk_byte_t const *keys, nk_byte_t const *values,
                                                          nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_size_t key_stride, nk_size_t value_stride,
                                                          nk_byte_t *packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end) {
    nk_size_t const depth_bytes = depth * 2;
    nk_attention_append_planes_simt_(keys, values, key_value_head_count, depth_bytes,
                                     nk_size_round_up_to_multiple_(depth_bytes, nk_attention_step_bytes_k), 0,
                                     append_counts, segment_count, key_stride, value_stride, packed, tasks_begin,
                                     tasks_end);
}

/** Appends 1-byte rows as @c nk_attention_pack_payload_b8_simt_ packs them, V transposed. */
NUMKONG_DEVICE void nk_attention_append_payload_b8_simt_(nk_byte_t const *keys, nk_byte_t const *values,
                                                         nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_size_t key_stride, nk_size_t value_stride,
                                                         nk_byte_t *packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end) {
    nk_attention_append_planes_simt_(keys, values, key_value_head_count, depth,
                                     nk_size_round_up_to_multiple_(depth, nk_attention_step_bytes_k), 1, append_counts,
                                     segment_count, key_stride, value_stride, packed, tasks_begin, tasks_end);
}

/** Copies the planes of BF16 keys and values with the b16 payload. */
NUMKONG_DEVICE void nk_attention_pack_payload_bf16_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                         nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_size_t key_stride,
                                                         nk_size_t value_stride, unsigned char *packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_pack_payload_b16_simt_((nk_byte_t const *)keys.elements, (nk_byte_t const *)values.elements,
                                        key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                        key_stride, value_stride, packed, tasks_begin, tasks_end);
}

/** Appends BF16 rows with the b16 payload. */
NUMKONG_DEVICE void nk_attention_append_payload_bf16_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                           nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_size_t key_stride, nk_size_t value_stride,
                                                           nk_byte_t *packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end) {
    nk_attention_append_payload_b16_simt_((nk_byte_t const *)keys.elements, (nk_byte_t const *)values.elements,
                                          key_value_head_count, depth, append_counts, segment_count, key_stride,
                                          value_stride, packed, tasks_begin, tasks_end);
}

/** Copies the planes of F16 keys and values with the b16 payload. */
NUMKONG_DEVICE void nk_attention_pack_payload_f16_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                        nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                        nk_size_t segment_count, nk_size_t key_stride,
                                                        nk_size_t value_stride, unsigned char *packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_pack_payload_b16_simt_((nk_byte_t const *)keys.elements, (nk_byte_t const *)values.elements,
                                        key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                        key_stride, value_stride, packed, tasks_begin, tasks_end);
}

/** Appends F16 rows with the b16 payload. */
NUMKONG_DEVICE void nk_attention_append_payload_f16_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                          nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_size_t key_stride, nk_size_t value_stride,
                                                          nk_byte_t *packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end) {
    nk_attention_append_payload_b16_simt_((nk_byte_t const *)keys.elements, (nk_byte_t const *)values.elements,
                                          key_value_head_count, depth, append_counts, segment_count, key_stride,
                                          value_stride, packed, tasks_begin, tasks_end);
}

/** Copies the planes of E4M3 keys and values with the b8 payload. */
NUMKONG_DEVICE void nk_attention_pack_payload_e4m3_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                         nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                         nk_size_t segment_count, nk_size_t key_stride,
                                                         nk_size_t value_stride, unsigned char *packed,
                                                         nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_pack_payload_b8_simt_((nk_byte_t const *)keys.elements, (nk_byte_t const *)values.elements,
                                       key_value_head_count, depth, key_offsets, key_lengths, segment_count, key_stride,
                                       value_stride, packed, tasks_begin, tasks_end);
}

/** Appends E4M3 rows with the b8 payload. */
NUMKONG_DEVICE void nk_attention_append_payload_e4m3_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                           nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_size_t key_stride, nk_size_t value_stride,
                                                           nk_byte_t *packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end) {
    nk_attention_append_payload_b8_simt_((nk_byte_t const *)keys.elements, (nk_byte_t const *)values.elements,
                                         key_value_head_count, depth, append_counts, segment_count, key_stride,
                                         value_stride, packed, tasks_begin, tasks_end);
}

/** Copies the planes of I8 keys and values with the b8 payload. */
NUMKONG_DEVICE void nk_attention_pack_payload_i8_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                       nk_size_t segment_count, nk_size_t key_stride,
                                                       nk_size_t value_stride, unsigned char *packed,
                                                       nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_pack_payload_b8_simt_((nk_byte_t const *)keys.elements, (nk_byte_t const *)values.elements,
                                       key_value_head_count, depth, key_offsets, key_lengths, segment_count, key_stride,
                                       value_stride, packed, tasks_begin, tasks_end);
}

/** Appends I8 rows with the b8 payload. */
NUMKONG_DEVICE void nk_attention_append_payload_i8_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                         nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_u32_t const *append_counts, nk_size_t segment_count,
                                                         nk_size_t key_stride, nk_size_t value_stride,
                                                         nk_byte_t *packed, nk_size_t tasks_begin,
                                                         nk_size_t tasks_end) {
    nk_attention_append_payload_b8_simt_((nk_byte_t const *)keys.elements, (nk_byte_t const *)values.elements,
                                         key_value_head_count, depth, append_counts, segment_count, key_stride,
                                         value_stride, packed, tasks_begin, tasks_end);
}

/** Writes byte @p byte of an NVFP4 K row: its E2M1 @p codes, then the UE4M3 @p scales of its
 *  16-element blocks, then zeros. */
NUMKONG_DEVICE nk_byte_t nk_attention_key_byte_nvfp4_simt_(nk_byte_t const *codes, nk_byte_t const *scales,
                                                           nk_size_t depth, nk_size_t byte) {
    return byte < depth / 2 ? codes[byte] : byte < depth / 2 + depth / 16 ? scales[byte - depth / 2] : 0;
}

/** Byte @p index of an NVFP4 V plane of @p positions_padded slots over the first @p length rows of
 *  E2M1 @p codes and UE4M3 @p scales: two slots' codes of one element, then a position's block
 *  scale, then zeros. */
NUMKONG_DEVICE nk_byte_t nk_attention_value_byte_nvfp4_simt_(nk_byte_t const *codes, nk_size_t codes_stride,
                                                             nk_byte_t const *scales, nk_size_t scales_stride,
                                                             nk_size_t length, nk_size_t positions_padded,
                                                             nk_size_t depth, nk_size_t index) {
    nk_size_t const codes_bytes = depth * (positions_padded / 2), blocks = depth / 16;
    if (index >= codes_bytes) {
        nk_size_t const position = (index - codes_bytes) / blocks, block = (index - codes_bytes) % blocks;
        return position < length ? scales[position * scales_stride + block] : (nk_byte_t)0;
    }
    nk_size_t const element = index / (positions_padded / 2);
    nk_size_t const even = nk_attention_slot_position_simt_(index % (positions_padded / 2) * 2);
    nk_u32_t const low = even < length ? nk_cast_nibble_simt_(codes + even * codes_stride, element) : 0;
    nk_u32_t const high = even + 1 < length ? nk_cast_nibble_simt_(codes + (even + 1) * codes_stride, element) : 0;
    return (nk_byte_t)(low | high << 4);
}

/**
 *  @brief Copies the planes of NVFP4 keys and values, one block per @b (segment,kv_head) task, at
 *      offsets the slots alone give, zeroing every padded byte, and with the window from task 0 the
 *      tensor scales of both into the header, null reading as 1.
 *
 *  Rows are @c nk_attention_row_bytes_simt_ long. A K row holds its E2M1 codes, then the UE4M3
 *  scales of its 16-element blocks. A V plane holds a depth row of codes per element, each
 *  @c nk_attention_slot_simt_ slot a nibble, the low one for an even slot, then a row of UE4M3
 *  scales per position, so every value keeps its own block scale and both planes stay exact.
 */
NUMKONG_DEVICE void nk_attention_pack_payload_nvfp4_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                          nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                          nk_size_t segment_count, nk_size_t key_stride,
                                                          nk_size_t value_stride, nk_byte_t *packed,
                                                          nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const row_bytes = nk_attention_row_bytes_simt_(nk_nvfp4_k, depth), blocks = depth / 16;
    nk_byte_t *payload = packed + nk_attention_payload_offset_simt_(segment_count, row_bytes);
    if (tasks_begin == 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)packed;
        header->key_tensor_scale = keys.tensor_scale ? *keys.tensor_scale : 1.0f;
        header->value_tensor_scale = values.tensor_scale ? *values.tensor_scale : 1.0f;
    }
    nk_size_t cursor_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task = tasks_begin + blockIdx.x; task < tasks_end; task += gridDim.x) {
        nk_size_t const segment = task / key_value_head_count, head = task % key_value_head_count;
        nk_attention_pack_advance_simt_(key_offsets, key_value_head_count, row_bytes, segment, &cursor_segment,
                                        &payload_offset);
        nk_size_t const length = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment), nk_attention_panel_k);
        nk_size_t const plane_bytes = positions_padded * row_bytes;
        nk_byte_t *keys_plane = payload + payload_offset + head * plane_bytes;
        nk_byte_t *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_size_t const first = key_offsets[segment];
        nk_byte_t const *key_codes = (nk_byte_t const *)keys.elements + first * key_stride + head * depth / 2;
        nk_byte_t const *key_scales = keys.scales + first * keys.scales_stride + head * blocks;
        nk_byte_t const *value_codes = (nk_byte_t const *)values.elements + first * value_stride + head * depth / 2;
        nk_byte_t const *value_scales = values.scales + first * values.scales_stride + head * blocks;
        for (nk_size_t index = threadIdx.x; index < plane_bytes; index += blockDim.x) {
            nk_size_t const position = index / row_bytes;
            keys_plane[index] = position < length
                                    ? nk_attention_key_byte_nvfp4_simt_(key_codes + position * key_stride,
                                                                        key_scales + position * keys.scales_stride,
                                                                        depth, index % row_bytes)
                                    : (nk_byte_t)0;
        }
        for (nk_size_t index = threadIdx.x; index < plane_bytes; index += blockDim.x)
            values_plane[index] = nk_attention_value_byte_nvfp4_simt_(
                value_codes, value_stride, value_scales, values.scales_stride, length, positions_padded, depth, index);
    }
}

/** Appends NVFP4 rows as @c nk_attention_pack_payload_nvfp4_simt_ packs them, after each segment's
 *  stored length and within its slot. A V byte shared by a stored and a new position keeps the
 *  stored nibble. Rows under other tensor scales than the pack's, null reading as 1, are left out:
 *  the first block sets the header's @c mismatched word, which stays set until the next pack, and
 *  its @c append_refused word, which the finish clears, without waiting on the host. */
NUMKONG_DEVICE void nk_attention_append_payload_nvfp4_simt_(nk_cross_operand_t keys, nk_cross_operand_t values,
                                                            nk_size_t key_value_head_count, nk_size_t depth,
                                                            nk_u32_t const *append_counts, nk_size_t segment_count,
                                                            nk_size_t key_stride, nk_size_t value_stride,
                                                            nk_byte_t *packed, nk_size_t tasks_begin,
                                                            nk_size_t tasks_end) {
    nk_size_t const row_bytes = nk_attention_row_bytes_simt_(nk_nvfp4_k, depth), blocks = depth / 16;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(packed, segment_count);
    nk_byte_t *payload = packed + nk_attention_payload_offset_simt_(segment_count, row_bytes);
    nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)packed;
    nk_u32_t const mismatched = (keys.tensor_scale ? *keys.tensor_scale : 1.0f) != header->key_tensor_scale ||
                                (values.tensor_scale ? *values.tensor_scale : 1.0f) != header->value_tensor_scale;
    // One leader sets both words, which its fence and ticket in the finish order before the last
    // block reads them, as they do the lengths
    if (mismatched && blockIdx.x == 0 && threadIdx.x == 0) header->mismatched = 1, header->append_refused = 1;
    if (mismatched) return;
    nk_size_t cursor_segment = 0, cursor_row = 0;
#pragma unroll 1 // Grid-stride over the window's tasks, as many as the caller asks.
    for (nk_size_t task = tasks_begin + blockIdx.x; task < tasks_end; task += gridDim.x) {
        nk_size_t const segment = task / key_value_head_count, head = task % key_value_head_count;
        nk_attention_append_advance_simt_(append_counts, segment, &cursor_segment, &cursor_row);
        nk_size_t const length = key_lengths[segment], slot = nk_attention_pack_slot_serial_(key_offsets, segment);
        nk_size_t const rows = nk_attention_append_rows_simt_(append_counts[segment], length, slot);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(slot, nk_attention_panel_k);
        nk_size_t const plane_bytes = positions_padded * row_bytes, codes_bytes = depth * (positions_padded / 2);
        nk_byte_t *keys_plane = payload + payload_offsets[segment] + head * plane_bytes;
        nk_byte_t *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_byte_t const *key_codes = (nk_byte_t const *)keys.elements + cursor_row * key_stride + head * depth / 2;
        nk_byte_t const *key_scales = keys.scales + cursor_row * keys.scales_stride + head * blocks;
        nk_byte_t const *value_codes = (nk_byte_t const *)values.elements + cursor_row * value_stride +
                                       head * depth / 2;
        nk_byte_t const *value_scales = values.scales + cursor_row * values.scales_stride + head * blocks;
#pragma unroll 1 // Bytes of the rows this task appends, as many as the caller asks.
        for (nk_size_t index = threadIdx.x; index < rows * row_bytes; index += blockDim.x) {
            nk_size_t const row = index / row_bytes;
            keys_plane[(length + row) * row_bytes + index % row_bytes] = nk_attention_key_byte_nvfp4_simt_(
                key_codes + row * key_stride, key_scales + row * keys.scales_stride, depth, index % row_bytes);
        }
#pragma unroll 1 // Block scales of the rows this task appends.
        for (nk_size_t index = threadIdx.x; index < rows * blocks; index += blockDim.x) {
            nk_size_t const row = index / blocks, block = index % blocks;
            values_plane[codes_bytes + (length + row) * blocks + block] =
                value_scales[row * values.scales_stride + block];
        }
        nk_size_t const pair_first = length / 2, pairs = nk_size_divide_round_up_(length + rows, 2) - pair_first;
#pragma unroll 1 // Code bytes holding a new position, per element.
        for (nk_size_t index = threadIdx.x; index < depth * pairs; index += blockDim.x) {
            nk_size_t const element = index / pairs, even = (pair_first + index % pairs) * 2;
            nk_byte_t *byte = values_plane + element * (positions_padded / 2) + nk_attention_slot_simt_(even) / 2;
            unsigned low = *byte & 0x0Fu, high = *byte >> 4;
            if (even >= length) low = nk_cast_nibble_simt_(value_codes + (even - length) * value_stride, element);
            if (even + 1 >= length && even + 1 < length + rows)
                high = nk_cast_nibble_simt_(value_codes + (even + 1 - length) * value_stride, element);
            *byte = (nk_byte_t)(low | high << 4);
        }
    }
}

/** Ends each block of an append's one kernel, which takes a ticket from the header once its threads
 *  read the lengths. The block drawing the last ticket advances the stored length of every segment
 *  in the window by the rows its append wrote, none when the append refused its rows, flags the
 *  header when a full slot clipped them, and returns the ticket and refusal to zero for whichever
 *  append comes next. */
NUMKONG_DEVICE void nk_attention_append_finish_simt_(nk_u32_t const *append_counts, nk_size_t key_value_head_count,
                                                     nk_size_t segment_count, nk_byte_t *packed, nk_size_t tasks_begin,
                                                     nk_size_t tasks_end) {
    __shared__ nk_u32_t ticket;
    nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)packed;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        ticket = atomicAdd(&header->append_ticket, 1u);
        // Orders the last block's length writes after every ticket it counted.
        __threadfence();
    }
    __syncthreads();
    if (ticket != gridDim.x - 1) return;
    nk_u32_t const refused = header->append_refused;
    // Every thread reads the refusal before the leader clears it.
    __syncthreads();
    if (refused) {
        if (threadIdx.x == 0) header->append_refused = 0, header->append_ticket = 0;
        return;
    }
    nk_u64_t *payload_offsets = (nk_u64_t *)(packed + sizeof(nk_attention_packed_header_t));
    nk_u32_t *key_offsets = (nk_u32_t *)(payload_offsets + segment_count);
    nk_u32_t *key_lengths = key_offsets + segment_count + 1;
#pragma unroll 1 // Segments of the window, as many as the caller asks.
    for (nk_size_t segment = tasks_begin / key_value_head_count + threadIdx.x;
         segment < tasks_end / key_value_head_count; segment += blockDim.x) {
        nk_size_t const length = key_lengths[segment];
        nk_size_t const rows = nk_attention_append_rows_simt_(append_counts[segment], length,
                                                              nk_attention_pack_slot_serial_(key_offsets, segment));
        key_lengths[segment] = (nk_u32_t)(length + rows);
        if (rows != append_counts[segment]) header->overflowed = 1;
    }
    if (threadIdx.x == 0) header->append_ticket = 0;
}

#pragma endregion Pack

#pragma region Backward

/** Everything one backward launch shares, passed by value as the kernels' only argument. */
typedef struct {

    /** Query rows, @c query_stride bytes apart. */
    unsigned char const *queries;

    /** The packed buffer the forward read, header first. */
    unsigned char const *packed;

    /** The forward's F32 output rows, @c output_stride bytes apart. */
    nk_f32_t const *output;

    /** Gradient of the loss with respect to the output, laid out like it. */
    nk_f32_t const *output_gradient;

    /** The forward's natural log-sum-exp per query token and head. */
    nk_f32_t const *log_sum_exp;

    /** Gradient with respect to the queries, rows @c query_gradient_stride bytes apart. */
    nk_f32_t *query_gradient;

    /** Gradients of the keys and values, rows @c key_value_gradient_stride bytes apart. */
    nk_f32_t *key_gradient;
    nk_f32_t *value_gradient;

    /** First query token of each segment. */
    nk_u32_t const *query_offsets;

    /** Query rows the call addresses, <tt>query_offsets[segments]</tt>. */
    nk_size_t query_token_count;

    nk_size_t head_count;
    nk_size_t key_value_head_count;
    nk_size_t depth;
    nk_size_t query_stride;
    nk_size_t output_stride;
    nk_size_t query_gradient_stride;
    nk_size_t key_value_gradient_stride;

    /** Score multiplier, and the same in base 2. */
    nk_f32_t scale;
    nk_f32_t scale2;

    /** Keys each query row sees around its position. */
    nk_diagonal_band_t band;

    /** The window over segments × key-value heads, its end clipped on the device. */
    nk_size_t tasks_begin;
    nk_size_t tasks_end;

    /** Whether a dQ row holds its dO as BF16 and D past it, until the query pass overwrites it. */
    int prepared;
} nk_attention_backward_arguments_t;

/** One backward task's segment: its keys and values planes, first key token, key count, plane rows
 *  and query rows, and the band row of its first query, aligning its queries to its keys' end. */
typedef struct {
    unsigned char const *keys_plane;
    unsigned char const *values_plane;
    nk_size_t key_first;
    nk_size_t length;
    nk_size_t positions_padded;
    nk_size_t rows;
    nk_size_t segment;
    nk_size_t key_value_head;
    nk_i64_t first_band_row;
} nk_attention_backward_task_t;

/** Resolves @p task of the window against the pack's directory. */
NUMKONG_DEVICE nk_attention_backward_task_t nk_attention_backward_task_simt_(
    nk_attention_backward_arguments_t const *arguments, nk_size_t task, nk_size_t row_bytes) {
    nk_size_t const segments = ((nk_attention_packed_header_t const *)arguments->packed)->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_serial_(arguments->packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_serial_(arguments->packed, segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_serial_(arguments->packed, segments);
    nk_attention_backward_task_t result;
    result.segment = task / arguments->key_value_head_count;
    result.key_value_head = task % arguments->key_value_head_count;
    result.key_first = key_offsets[result.segment];
    result.length = key_lengths[result.segment];
    result.positions_padded = nk_size_round_up_to_multiple_(nk_attention_pack_slot_serial_(key_offsets, result.segment),
                                                            nk_attention_panel_k);
    result.rows = arguments->query_offsets[result.segment + 1] - arguments->query_offsets[result.segment];
    result.first_band_row = (nk_i64_t)result.length - (nk_i64_t)result.rows;
    nk_size_t const plane_bytes = result.positions_padded * row_bytes;
    result.keys_plane = arguments->packed + nk_attention_payload_offset_simt_(segments, row_bytes) +
                        payload_offsets[result.segment] + result.key_value_head * plane_bytes;
    result.values_plane = result.keys_plane + arguments->key_value_head_count * plane_bytes;
    return result;
}

/** The one past the last task of the window, clipped to the pack's segments × key-value heads. */
NUMKONG_DEVICE nk_size_t nk_attention_backward_task_end_simt_(nk_attention_backward_arguments_t const *arguments) {
    nk_size_t const tasks = ((nk_attention_packed_header_t const *)arguments->packed)->segments *
                            arguments->key_value_head_count;
    return arguments->tasks_end < tasks ? arguments->tasks_end : tasks;
}

/** Fills the backward arguments, @p tasks_end left for the device to clip. */
NUMKONG_INLINE nk_attention_backward_arguments_t nk_attention_backward_arguments_init_simt_(
    void const *queries, void const *packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_backward_arguments_t arguments;
    arguments.queries = (unsigned char const *)queries, arguments.packed = (unsigned char const *)packed;
    arguments.output = output, arguments.output_gradient = output_gradient, arguments.log_sum_exp = log_sum_exp;
    arguments.query_gradient = query_gradient, arguments.key_gradient = key_gradient;
    arguments.value_gradient = value_gradient;
    arguments.query_offsets = query_offsets, arguments.query_token_count = query_token_count;
    arguments.head_count = head_count, arguments.key_value_head_count = key_value_head_count, arguments.depth = depth;
    arguments.query_stride = query_stride, arguments.output_stride = output_stride;
    arguments.query_gradient_stride = query_gradient_stride;
    arguments.key_value_gradient_stride = key_value_gradient_stride;
    arguments.scale = scale, arguments.scale2 = scale * NUMKONG_F32_LOG2E_;
    arguments.band.subdiagonals = keys_before, arguments.band.superdiagonals = keys_after;
    arguments.tasks_begin = tasks_begin, arguments.tasks_end = tasks_end;
    arguments.prepared = 0;
    return arguments;
}

#pragma endregion Backward

#pragma region Launch Arguments

/** The arguments of one launch, with the shared-memory offsets zero for the capability to place and
 *  @p tasks_end left for the device to clip. */
NUMKONG_INLINE nk_attention_arguments_t nk_attention_arguments_init_simt_(
    void const *queries, void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count,
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_f32_t score_scale, nk_f32_t output_scale,
    nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_arguments_t arguments;
    arguments.queries = (unsigned char const *)queries, arguments.packed = (unsigned char const *)packed;
    arguments.query_scales = NUMKONG_NULL, arguments.query_scales_stride = 0;
    arguments.query_tensor_scale = NUMKONG_NULL;
    arguments.output = output, arguments.log_sum_exp = log_sum_exp, arguments.query_offsets = query_offsets;
    arguments.query_token_count = query_token_count;
    arguments.head_count = head_count, arguments.key_value_head_count = key_value_head_count;
    arguments.depth = depth, arguments.query_stride = query_stride, arguments.output_stride = output_stride;
    arguments.band.subdiagonals = keys_before, arguments.band.superdiagonals = keys_after;
    arguments.tasks_begin = tasks_begin, arguments.tasks_end = tasks_end;
    arguments.scale2 = scale * NUMKONG_F32_LOG2E_;
    arguments.score_scale = score_scale, arguments.output_scale = output_scale;
    arguments.key_offset[0] = arguments.key_offset[1] = 0;
    arguments.value_offset[0] = arguments.value_offset[1] = 0;
    arguments.query_offset[0] = arguments.query_offset[1] = 0;
    return arguments;
}

#pragma endregion Launch Arguments

#pragma region Attention Macros

/** Generates the host-side size of a pack: header, directory, and both planes of every
 *  segment and head. */
#define nk_define_attention_pack_size_simt_(input_type_name, isa_suffix)                                      \
    NUMKONG_API nk_status_t nk_attention_pack_size_##input_type_name##_##isa_suffix(                          \
        nk_size_t key_value_head_count, nk_size_t depth, nk_size_t token_count, nk_size_t segment_count,      \
        nk_size_t *bytes) {                                                                                   \
        *bytes = nk_attention_pack_size_simt_(key_value_head_count, token_count, segment_count,               \
                                              nk_attention_row_bytes_simt_(nk_##input_type_name##_k, depth)); \
        return nk_success_k;                                                                                  \
    }

/**
 *  @brief Generates the narrow and wide kernels of one dtype, unmasked and masked by the band, and
 *      the fallback kernel, then the public attention entry point over them, picking the masked
 *      pair unless the band reaches every key, and passing them to the capability's launch.
 *
 *  The entry point refuses a pack of another capability where the host reads its header in place,
 *  and trusts a pack only the device reaches, as reading that header would wait on the stream.
 *
 *  @param[in] input_type The dtype, like @c bf16.
 *  @param[in] isa_suffix The capability, like @c ampere, whose tile
 *      @c nk_attention_tile_<type>_<capability>_ the kernels run and whose launch
 *      @c nk_attention_launch_<type>_<capability>_ the entry point calls.
 *  @param[in] vendor The vendor floor, @c cuda or @c rocm, whose
 *      @c nk_attention_fallback_<type>_<vendor>_ runs the depths the tile does not take.
 */
#define nk_define_attention_packed_simt_(input_type, isa_suffix, vendor)                                               \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                                \
        nk_attention_packed_##input_type##_narrow_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {         \
        nk_attention_tile_##input_type##_##isa_suffix##_(nk_attention_width_128_k, nk_attention_mask_none_k,           \
                                                         &arguments);                                                  \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                                \
        nk_attention_packed_##input_type##_wide_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {           \
        nk_attention_tile_##input_type##_##isa_suffix##_(nk_attention_width_256_k, nk_attention_mask_none_k,           \
                                                         &arguments);                                                  \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                                \
        nk_attention_packed_##input_type##_narrow_masked_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {  \
        nk_attention_tile_##input_type##_##isa_suffix##_(nk_attention_width_128_k, nk_attention_mask_diagonal_band_k,  \
                                                         &arguments);                                                  \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                                \
        nk_attention_packed_##input_type##_wide_masked_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {    \
        nk_attention_tile_##input_type##_##isa_suffix##_(nk_attention_width_256_k, nk_attention_mask_diagonal_band_k,  \
                                                         &arguments);                                                  \
    }                                                                                                                  \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                                \
        nk_attention_packed_##input_type##_fallback_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {       \
        nk_attention_fallback_##input_type##_##vendor##_(&arguments);                                                  \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_attention_packed_workspace_##input_type##_##isa_suffix(                                 \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,            \
        nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {                  \
        nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),    \
            nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);                                       \
        workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;                    \
        return nk_success_k;                                                                                           \
    }                                                                                                                  \
    NUMKONG_API nk_status_t nk_attention_packed_##input_type##_##isa_suffix(                                           \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,          \
        nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,                      \
        nk_##input_type##_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,    \
        nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,   \
        nk_size_t workspace_bytes, nk_stream_t stream) {                                                               \
        nk_unused_(workspace), nk_unused_(workspace_bytes);                                                            \
        nk_cross_operand_t const query = {queries, NUMKONG_NULL, 0, NUMKONG_NULL};                                     \
        nk_status_t const reached = nk_attention_accessible_##vendor##_(                                               \
            head_count, depth, query_offsets, query_token_count, &query, query_stride,                                 \
            head_count * depth * sizeof(nk_##input_type##_t), 0, key_value_packed, output, output_stride, log_sum_exp, \
            stream);                                                                                                   \
        if (reached != nk_success_k) return reached;                                                                   \
        if (nk_address_hosted_##vendor##_(key_value_packed) &&                                                         \
            !nk_attention_packed_by_serial_(key_value_packed, nk_cap_##isa_suffix##_k))                                \
            return nk_pack_mismatch_k;                                                                                 \
        int const masked = keys_before != NUMKONG_SIZE_MAX || keys_after != NUMKONG_SIZE_MAX;                          \
        return nk_attention_launch_##input_type##_##isa_suffix##_(                                                     \
            masked ? (void const *)nk_attention_packed_##input_type##_narrow_masked_##isa_suffix##_kernel_             \
                   : (void const *)nk_attention_packed_##input_type##_narrow_##isa_suffix##_kernel_,                   \
            masked ? (void const *)nk_attention_packed_##input_type##_wide_masked_##isa_suffix##_kernel_               \
                   : (void const *)nk_attention_packed_##input_type##_wide_##isa_suffix##_kernel_,                     \
            (void const *)nk_attention_packed_##input_type##_fallback_##isa_suffix##_kernel_, queries,                 \
            key_value_packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets,             \
            query_token_count, query_stride, output_stride, scale, keys_before, keys_after, tasks_begin, tasks_end,    \
            stream);                                                                                                   \
    }

/**
 *  @brief Generates the narrow and wide kernels of one block-scaled dtype, unmasked and masked by
 *      the band, and the fallback kernel, then the public attention entry point over them, taking
 *      the queries with their scales, through the tier's @p launch.
 *  @sa nk_define_attention_packed_simt_ for the kernels and the packs the entry point checks.
 */
#define nk_define_attention_packed_scaled_simt_(input_type, isa_suffix, vendor, launch)                               \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_narrow_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {        \
        nk_attention_tile_##input_type##_##isa_suffix##_(nk_attention_width_128_k, nk_attention_mask_none_k,          \
                                                         &arguments);                                                 \
    }                                                                                                                 \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_wide_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {          \
        nk_attention_tile_##input_type##_##isa_suffix##_(nk_attention_width_256_k, nk_attention_mask_none_k,          \
                                                         &arguments);                                                 \
    }                                                                                                                 \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_narrow_masked_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) { \
        nk_attention_tile_##input_type##_##isa_suffix##_(nk_attention_width_128_k, nk_attention_mask_diagonal_band_k, \
                                                         &arguments);                                                 \
    }                                                                                                                 \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_wide_masked_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {   \
        nk_attention_tile_##input_type##_##isa_suffix##_(nk_attention_width_256_k, nk_attention_mask_diagonal_band_k, \
                                                         &arguments);                                                 \
    }                                                                                                                 \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_fallback_##isa_suffix##_kernel_(nk_attention_arguments_t arguments) {      \
        nk_attention_fallback_##input_type##_##vendor##_(&arguments);                                                 \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_attention_packed_workspace_##input_type##_##isa_suffix(                                \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,           \
        nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {                 \
        nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),   \
            nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);                                      \
        workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;                   \
        return nk_success_k;                                                                                          \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_attention_packed_##input_type##_##isa_suffix(                                          \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,         \
        nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,                     \
        nk_cross_##input_type##_operand_t const *queries, nk_size_t query_stride, void const *key_value_packed,       \
        nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, \
        void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                                             \
        nk_unused_(workspace), nk_unused_(workspace_bytes);                                                           \
        if (!nk_cross_whole_blocks_serial_(nk_##input_type##_k, depth)) return nk_unexpected_dimensions_k;            \
        nk_cross_operand_t const query = nk_cross_operand_serial_(nk_##input_type##_k, queries, query_stride);        \
        nk_status_t const reached = nk_attention_accessible_##vendor##_(                                              \
            head_count, depth, query_offsets, query_token_count, &query, query_stride,                                \
            nk_attention_codes_bytes_simt_(nk_##input_type##_k, head_count * depth),                                  \
            nk_cross_scale_blocks_serial_(nk_##input_type##_k, head_count * depth), key_value_packed, output,         \
            output_stride, log_sum_exp, stream);                                                                      \
        if (reached != nk_success_k) return reached;                                                                  \
        if (nk_address_hosted_##vendor##_(key_value_packed) &&                                                        \
            !nk_attention_packed_by_serial_(key_value_packed, nk_cap_##isa_suffix##_k))                               \
            return nk_pack_mismatch_k;                                                                                \
        int const masked = keys_before != NUMKONG_SIZE_MAX || keys_after != NUMKONG_SIZE_MAX;                         \
        return launch(masked ? (void const *)nk_attention_packed_##input_type##_narrow_masked_##isa_suffix##_kernel_  \
                             : (void const *)nk_attention_packed_##input_type##_narrow_##isa_suffix##_kernel_,        \
                      masked ? (void const *)nk_attention_packed_##input_type##_wide_masked_##isa_suffix##_kernel_    \
                             : (void const *)nk_attention_packed_##input_type##_wide_##isa_suffix##_kernel_,          \
                      (void const *)nk_attention_packed_##input_type##_fallback_##isa_suffix##_kernel_, &query,       \
                      key_value_packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets,  \
                      query_token_count, query_stride, output_stride, scale, keys_before, keys_after, tasks_begin,    \
                      tasks_end, stream);                                                                             \
    }

#pragma endregion Attention Macros

#pragma region Rotary Embeddings

/** Everything one RoPE launch shares, passed by value as the kernels' only argument. */
typedef struct {
    unsigned char const *x;
    nk_f32_t const *cos;
    nk_f32_t const *sin;
    unsigned char *y;
    nk_size_t head_count;
    nk_size_t half_depth;
    nk_size_t heads;
    nk_size_t x_stride;
    nk_size_t y_stride;
} nk_attention_rope_arguments_t;

#pragma endregion Rotary Embeddings

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_ATTENTION_SIMT_CUH
