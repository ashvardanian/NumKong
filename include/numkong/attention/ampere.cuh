/**
 *  @file include/numkong/attention/ampere.cuh
 *  @author Ash Vardanian
 *  @date September 22, 2026
 *  @brief Ragged attention for NVIDIA Ampere and newer.
 *
 *  @sa c/numkong/attention.h
 *  @sa include/numkong/dots/ampere.cuh
 *
 *  FlashAttention-2 on warp-level <tt>mma.sync</tt>: four warps own 64 rows folding the GQA group, stream
 *  K and V panels through <tt>cp.async</tt>, and keep a base-2 online softmax per row; blocks of at most
 *  16 rows split every panel across the warps instead. BF16 multiplies on BF16 MMA, E4M3 converts
 *  to F16 for F16 MMA, I8 runs exact integer MMA with U8 probabilities, and depths above 256 fall
 *  back to the @c cuda kernel. The pack layout and the work scheduler are the @c cuda capability's.
 *
 *  The BF16 backward is FlashAttention-2's on the same MMAs, recomputing P from the log-sum-exp:
 *  blocks of 64 keys accumulate dK and dV over the rows that see them, then blocks of 64 rows
 *  accumulate dQ over their keys, both in registers and without atomics, 128 gradient columns at a
 *  time: heads past 128 dimensions recompute S and dP for each slice. Heads past 256, or past the
 *  device's shared memory, run the @c cuda loops.
 */
#ifndef NUMKONG_ATTENTION_AMPERE_CUH
#define NUMKONG_ATTENTION_AMPERE_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_AMPERE_

#include "numkong/attention/cuda.cuh" // `nk_attention_schedule_next_cuda_`, `nk_attention_fallback_bf16_cuda_`
#include "numkong/dots/ampere.cuh" // `nk_mma_bf16_ampere_`, `nk_load_matrices_x4_ampere_`, `nk_copy_b128_async_ampere_`
#include "numkong/cast/ampere.cuh" // `nk_f32x2_to_bf16x2_ampere_`, `nk_f32x2_to_f16x2_ampere_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Configuration

enum {
    nk_attention_warp_rows_ampere_k = 16,
    nk_attention_wide_panel_ampere_k = 32,
    nk_attention_group_ampere_k = 16,
    nk_attention_row_padding_ampere_k = 16,
    nk_attention_narrow_depth_ampere_k = 128,
    nk_attention_wide_depth_ampere_k = 256,
    nk_attention_tiles_ampere_k = nk_attention_wide_depth_ampere_k / 8,
    nk_attention_merge_tiles_ampere_k = nk_attention_narrow_depth_ampere_k / 8,
    nk_attention_merge_rounds_ampere_k = nk_attention_tiles_ampere_k / nk_attention_merge_tiles_ampere_k,
    nk_attention_position_groups_ampere_k = nk_attention_panel_k / nk_attention_group_ampere_k,
    nk_attention_query_steps_ampere_k = nk_attention_narrow_depth_ampere_k * 2 / nk_attention_step_bytes_k,
};

/** How the 4 warps of a block share an item. */
typedef enum {
    nk_attention_split_rows_k,      // each warp owns 16 of the 64 rows and every position of each panel
    nk_attention_split_positions_k, // each warp owns 16 positions of each 64-position panel and all 16 rows
} nk_attention_split_t;

#pragma endregion Configuration

#pragma region Fragments

NUMKONG_DEVICE void nk_attention_scores_bf16_ampere_(nk_fui32_t scores[2][4], nk_u32_t const query[8],
                                                     nk_u32_t const keys[4]) {
    nk_mma_bf16_ampere_(scores[0], query, keys[0], keys[1]);
    nk_mma_bf16_ampere_(scores[1], query, keys[2], keys[3]);
}

NUMKONG_DEVICE void nk_attention_scores_f16_ampere_(nk_fui32_t scores[2][4], nk_u32_t const query[8],
                                                    nk_u32_t const keys[4]) {
    nk_mma_f16_ampere_(scores[0], query, keys[0], keys[1]);
    nk_mma_f16_ampere_(scores[1], query, keys[2], keys[3]);
}

/** Converts K to F16 as the E4M3 dots do, in the order @c nk_attention_query_ampere_ gives Q. */
NUMKONG_DEVICE void nk_attention_scores_e4m3_ampere_(nk_fui32_t scores[2][4], nk_u32_t const query[8],
                                                     nk_u32_t const keys[4]) {
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile) {
        nk_u32_t first_low, first_high, second_low, second_high;
        nk_e4m3x4_to_f16x4_ampere_(keys[tile * 2], &first_low, &first_high);
        nk_e4m3x4_to_f16x4_ampere_(keys[tile * 2 + 1], &second_low, &second_high);
        nk_mma_f16_ampere_(scores[tile], query, first_low, first_high);
        nk_mma_f16_ampere_(scores[tile], query + 4, second_low, second_high);
    }
}

NUMKONG_DEVICE void nk_attention_scores_i8_ampere_(nk_fui32_t scores[2][4], nk_u32_t const query[8],
                                                   nk_u32_t const keys[4]) {
    nk_mma_i8_ampere_(scores[0], query, keys[0], keys[1]);
    nk_mma_i8_ampere_(scores[1], query, keys[2], keys[3]);
}

/** Q's A fragment for one 32-byte depth step, as loaded: the MMAs take the dtype's own codes. */
NUMKONG_DEVICE void nk_attention_query_copy_ampere_(nk_u32_t const fragment[4], nk_u32_t query[8]) {
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index) query[index] = fragment[index];
}

/** Q's A fragment for one 32-byte depth step, E4M3 codes converted once into two F16 fragments of
 *  16 depths each. */
NUMKONG_DEVICE void nk_attention_query_e4m3_ampere_(nk_u32_t const fragment[4], nk_u32_t query[8]) {
    nk_u32_t low[4], high[4];
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index)
        nk_e4m3x4_to_f16x4_ampere_(fragment[index], &low[index], &high[index]);
    query[0] = low[0], query[1] = low[1], query[2] = high[0], query[3] = high[1];
    query[4] = low[2], query[5] = low[3], query[6] = high[2], query[7] = high[3];
}

NUMKONG_DEVICE void nk_attention_weights_bf16_ampere_(nk_f32_t const probabilities[4], nk_u32_t packed[2],
                                                      nk_f32_t *sum) {
    packed[0] = nk_f32x2_to_bf16x2_ampere_(probabilities[0], probabilities[1]);
    packed[1] = nk_f32x2_to_bf16x2_ampere_(probabilities[2], probabilities[3]);
    *sum += (__uint_as_float(packed[0] << 16) + __uint_as_float(packed[0] & 0xFFFF0000u)) +
            (__uint_as_float(packed[1] << 16) + __uint_as_float(packed[1] & 0xFFFF0000u));
}

NUMKONG_DEVICE void nk_attention_weights_f16_ampere_(nk_f32_t const probabilities[4], nk_u32_t packed[2],
                                                     nk_f32_t *sum) {
    packed[0] = nk_f32x2_to_f16x2_ampere_(probabilities[0], probabilities[1]);
    packed[1] = nk_f32x2_to_f16x2_ampere_(probabilities[2], probabilities[3]);
#pragma unroll 2
    for (unsigned word = 0; word != 2; ++word)
        *sum += __half2float(__ushort_as_half((unsigned short)(packed[word] & 0xFFFFu))) +
                __half2float(__ushort_as_half((unsigned short)(packed[word] >> 16)));
}

/** The sum @c nk_attention_weights_bf16_ampere_ adds for a probability of one, the unit a row's
 *  weights sum counts in. */
NUMKONG_DEVICE nk_f32_t nk_attention_weight_unit_bf16_ampere_(void) {
    nk_f32_t const probabilities[4] = {1, 0, 0, 0};
    nk_u32_t packed[2];
    nk_f32_t unit = 0;
    nk_attention_weights_bf16_ampere_(probabilities, packed, &unit);
    return unit;
}

/** The sum @c nk_attention_weights_f16_ampere_ adds for a probability of one. */
NUMKONG_DEVICE nk_f32_t nk_attention_weight_unit_f16_ampere_(void) {
    nk_f32_t const probabilities[4] = {1, 0, 0, 0};
    nk_u32_t packed[2];
    nk_f32_t unit = 0;
    nk_attention_weights_f16_ampere_(probabilities, packed, &unit);
    return unit;
}

/** U8 weights round(255 · p), the max-scoring position landing on 255. */
NUMKONG_DEVICE void nk_attention_weights_u8_ampere_(nk_f32_t const probabilities[4], nk_u32_t packed[2],
                                                    nk_f32_t *sum) {
    nk_u32_t bytes = 0, total = 0;
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index) {
        // A round-down add of 2²³ truncates at the full F32 rate; sm_103 converts at 2 per clock
        nk_u32_t const weight = __float_as_uint(__fadd_rd(probabilities[index] * 255.0f + 0.5f, 8388608.0f)) -
                                0x4B000000u;
        bytes |= weight << (index * 8), total += weight;
    }
    packed[0] = bytes, packed[1] = 0;
    *sum += (nk_f32_t)total;
}

/** The sum @c nk_attention_weights_u8_ampere_ adds for a probability of one. */
NUMKONG_DEVICE nk_f32_t nk_attention_weight_unit_u8_ampere_(void) {
    nk_f32_t const probabilities[4] = {1, 0, 0, 0};
    nk_u32_t packed[2];
    nk_f32_t unit = 0;
    nk_attention_weights_u8_ampere_(probabilities, packed, &unit);
    return unit;
}

/** Packs a chunk's exponentials in @p tile_scores into F16 A fragments of P · V per position group,
 *  adding the weights to @p row_sum. */
NUMKONG_DEVICE void nk_attention_pack_weights_f16_ampere_(
    nk_fui32_t const tile_scores[2 * nk_attention_position_groups_ampere_k][4], unsigned groups, nk_f32_t row_sum[2],
    nk_u32_t probabilities[nk_attention_position_groups_ampere_k][4]) {
#pragma unroll nk_attention_position_groups_ampere_k
    for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
        if (position_group >= groups) continue;
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            nk_f32_t const four[4] = {
                tile_scores[position_group * 2][half * 2].f, tile_scores[position_group * 2][half * 2 + 1].f,
                tile_scores[position_group * 2 + 1][half * 2].f, tile_scores[position_group * 2 + 1][half * 2 + 1].f};
            nk_u32_t packed[2];
            nk_attention_weights_f16_ampere_(four, packed, &row_sum[half]);
            probabilities[position_group][half] = packed[0];
            probabilities[position_group][half + 2] = packed[1];
        }
    }
}

#pragma endregion Fragments

#pragma region Tile

/** Issues @p rows × @p row_bytes bytes of a position-major plane from @p first_position into
 *  padded shared rows. */
NUMKONG_DEVICE void nk_attention_stage_rows_ampere_(unsigned char *shared, unsigned char const *plane,
                                                    nk_size_t first_position, unsigned rows, unsigned row_bytes) {
    unsigned const chunks_per_row = row_bytes >> 4, chunks = rows * chunks_per_row;
    unsigned const row_stride = row_bytes + nk_attention_row_padding_ampere_k;
    for (unsigned chunk = threadIdx.x; chunk < chunks; chunk += nk_attention_threads_k) {
        unsigned const row = chunk / chunks_per_row, column = chunk - row * chunks_per_row;
        nk_copy_b128_async_ampere_(nk_shared_address_ampere_(shared + row * row_stride + (column << 4)),
                                   plane + (first_position + row) * row_bytes + (column << 4), 16);
    }
}

/** Issues @p panel slots of every depth row of a transposed V plane from @p first_position, rows
 *  @p panel bytes wide in the shared swizzle of that width. */
NUMKONG_DEVICE void nk_attention_stage_columns_ampere_(unsigned char *shared, unsigned char const *plane,
                                                       nk_size_t positions_padded, nk_size_t first_position,
                                                       unsigned panel, unsigned depth_rows) {
    unsigned const chunks_per_row = panel >> 4, chunks = depth_rows * chunks_per_row;
    for (unsigned chunk = threadIdx.x; chunk < chunks; chunk += nk_attention_threads_k) {
        unsigned const row = chunk / chunks_per_row, column = chunk - row * chunks_per_row;
        nk_copy_b128_async_ampere_(
            nk_shared_address_ampere_(shared + nk_swizzled_offset_xor_line_simt_(row, column << 4, panel)),
            plane + row * positions_padded + first_position + (column << 4), 16);
    }
}

/** Where one block's work item sits: the panels its rows see, the shared buffers that stage them,
 *  and the packed planes they come from. */
typedef struct {
    unsigned panel, warp_row_base, chunk_offset, block_rows;
    unsigned row_bytes, row_stride, depth_steps, depth_padded, depth_tiles, value_stride;
    unsigned char *keys_shared, *values_shared, *queries_shared;
    unsigned char const *keys_plane, *values_plane;
    nk_size_t length, positions_padded;
    nk_diagonal_band_t band;
    unsigned warp_rows, panel_first, panel_end;
    nk_i64_t warp_first;
} nk_attention_frame_ampere_t;

/**
 *  @brief Places one work item on one block: panel width and where Q fragments live per
 *      @p width, which warps own which rows per @p split, and the panels its rows see.
 *  @param[in] mask Whether chunks crossing the band's edges mask their scores, see
 *      @c nk_attention_mask_t; chunks past the segment's keys always do.
 *  @param[in] element_bytes Bytes of one input element: 2 keeps V position-major, 1 transposes it.
 *  @param[in] row_bytes Bytes of a pack row, as @c nk_attention_row_bytes_simt_ gives them.
 */
NUMKONG_DEVICE nk_attention_frame_ampere_t nk_attention_frame_ampere_(
    nk_attention_width_t width, nk_attention_mask_t mask, nk_attention_split_t split, unsigned element_bytes,
    unsigned row_bytes, nk_attention_arguments_t const *arguments, nk_attention_work_t const *work, nk_byte_t *shared) {
    nk_attention_frame_ampere_t frame;
    unsigned const warp = threadIdx.x >> 5;
    frame.panel = split == nk_attention_split_positions_k || width == nk_attention_width_128_k
                      ? nk_attention_panel_k
                      : nk_attention_wide_panel_ampere_k;
    frame.warp_row_base = split == nk_attention_split_rows_k ? warp * nk_attention_warp_rows_ampere_k : 0;
    frame.chunk_offset = split == nk_attention_split_positions_k ? warp * nk_attention_group_ampere_k : 0;
    frame.block_rows = split == nk_attention_split_rows_k ? nk_attention_block_rows_k : nk_attention_warp_rows_ampere_k;

    nk_size_t const depth = arguments->depth;
    frame.row_bytes = row_bytes;
    frame.row_stride = frame.row_bytes + nk_attention_row_padding_ampere_k;
    frame.depth_steps = frame.row_bytes / nk_attention_step_bytes_k;
    frame.depth_padded = (unsigned)(nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k) /
                                    element_bytes);
    frame.depth_tiles = frame.depth_padded / 8;
    frame.value_stride = element_bytes == 2 ? frame.row_stride : frame.panel;
    frame.keys_shared = shared + arguments->key_offset[split];
    frame.values_shared = shared + arguments->value_offset[split];
    frame.queries_shared = shared + arguments->query_offset[split];

    nk_size_t plane_bytes;
    frame.keys_plane = nk_attention_keys_plane_simt_(arguments, work, frame.row_bytes, &frame.length, &plane_bytes);
    frame.values_plane = frame.keys_plane + arguments->key_value_head_count * plane_bytes;
    frame.positions_padded = plane_bytes / frame.row_bytes;

    // A thread holds rows `group` and `group + 8` of its warp's 16, which classify chunks jointly.
    frame.band = nk_attention_kernel_band_simt_(mask, arguments);
    frame.warp_rows = work->row_count > frame.warp_row_base ? min((unsigned)work->row_count - frame.warp_row_base, 16u)
                                                            : 0;
    frame.warp_first = nk_attention_row_position_simt_(work, frame.warp_row_base, frame.length);
    nk_size_t block_begin, block_end;
    nk_attention_rows_keys_simt_(frame.band, nk_attention_row_position_simt_(work, 0, frame.length),
                                 nk_attention_row_position_simt_(work, work->row_count - 1, frame.length), frame.length,
                                 &block_begin, &block_end);
    frame.panel_first = (unsigned)(block_begin / frame.panel);
    frame.panel_end = block_begin < block_end ? (unsigned)nk_size_divide_round_up_(block_end, frame.panel)
                                              : frame.panel_first;
    return frame;
}

/**
 *  @brief Turns a chunk's raw scores into the exponentials of its online softmax: scales them,
 *      masks the columns the band hides, folds the chunk's maxima into @p row_max and rescales
 *      @p row_sum, with the factor the output needs in @p correction.
 *  @param[in] epilogue F32 scores, or exact I32 ones converted first.
 *  @param[in] coverage How the band covers this chunk for this warp's rows.
 */
NUMKONG_DEVICE void nk_attention_softmax_ampere_(nk_cross_epilogue_t epilogue,
                                                 nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4],
                                                 nk_attention_frame_ampere_t const *frame, unsigned groups,
                                                 nk_attention_work_t const *work, nk_f32_t scale2,
                                                 nk_diagonal_band_coverage_t coverage, unsigned chunk_begin,
                                                 nk_f32_t row_max[2], nk_f32_t row_sum[2], nk_f32_t correction[2]) {
    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 31, group = lane >> 2, quad = lane & 3;
    unsigned const chunk_keys = groups * nk_attention_group_ampere_k;
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
        if (tile >= 2 * groups) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            tile_scores[tile][element].f = (epilogue == nk_cross_epilogue_i32_to_f32_k
                                                ? (nk_f32_t)tile_scores[tile][element].i
                                                : tile_scores[tile][element].f) *
                                           scale2;
    }
    if (coverage == nk_diagonal_band_crossing_k) {
        nk_u32_t visible[2][2] = {{0, 0}, {0, 0}};
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const local = frame->warp_row_base + group + half * 8;
            if (local >= work->row_count) continue;
            nk_i64_t const row = nk_attention_row_position_simt_(work, local, frame->length);
#pragma unroll 2
            for (unsigned word = 0; word != 2; ++word) {
                if (word * 32 >= chunk_keys) continue;
                visible[half][word] = nk_diagonal_band_row_mask_simt_(frame->band, row, chunk_begin + word * 32,
                                                                      frame->length);
            }
        }
#pragma unroll 2 * nk_attention_position_groups_ampere_k
        for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
            if (tile >= 2 * groups) continue;
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element) {
                unsigned const offset = tile * 8 + quad * 2 + (element & 1);
                if (!((visible[element >> 1][offset >> 5] >> (offset & 31)) & 1))
                    tile_scores[tile][element].f = negative_infinity;
            }
        }
    }
    nk_f32_t subtrahend[2];
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        nk_f32_t chunk_max = negative_infinity;
#pragma unroll 2 * nk_attention_position_groups_ampere_k
        for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
            if (tile >= 2 * groups) continue;
            chunk_max = fmaxf(chunk_max, fmaxf(tile_scores[tile][half * 2].f, tile_scores[tile][half * 2 + 1].f));
        }
        chunk_max = fmaxf(chunk_max, __shfl_xor_sync(0xFFFFFFFFu, chunk_max, 1));
        chunk_max = fmaxf(chunk_max, __shfl_xor_sync(0xFFFFFFFFu, chunk_max, 2));
        nk_f32_t const new_max = fmaxf(row_max[half], chunk_max);
        // With every key so far masked, subtracting 0 keeps `exp2(-∞ - max)` from turning into NaN.
        subtrahend[half] = new_max == negative_infinity ? 0.0f : new_max;
        correction[half] = nk_f32_exp2_cuda_(row_max[half] - subtrahend[half]);
        row_max[half] = new_max;
        row_sum[half] *= correction[half];
    }
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
        if (tile >= 2 * groups) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            tile_scores[tile][element].f = nk_f32_exp2_cuda_(tile_scores[tile][element].f - subtrahend[element >> 1]);
    }
}

/** Scales the output accumulators of an F32 epilogue by the @p correction of the new row maxima. */
NUMKONG_DEVICE void nk_attention_rescale_ampere_(nk_fui32_t output[][4], unsigned max_tiles, unsigned depth_tiles,
                                                 nk_f32_t const correction[2]) {
#pragma unroll nk_attention_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_tiles_ampere_k; ++tile) {
        if (tile >= max_tiles || tile >= depth_tiles) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) output[tile][element].f *= correction[element >> 1];
    }
}

/** Copies a round of this warp's output tiles from tile @p first, those under @p depth_tiles, into
 *  exchange slot @p slot of @p combined. */
NUMKONG_DEVICE void nk_attention_stash_output_ampere_(nk_f32_t *combined, nk_fui32_t const output[][4], unsigned slot,
                                                      unsigned first, unsigned depth_tiles) {
    unsigned const lane = threadIdx.x & 31;
#pragma unroll nk_attention_merge_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_merge_tiles_ampere_k; ++tile) {
        if (first + tile >= depth_tiles) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            combined[((slot * nk_attention_merge_tiles_ampere_k + tile) * 4 + element) * 32 + lane] =
                output[first + tile][element].f;
    }
}

/** Adds exchange slot @p slot of @p combined, scaled by @p factor, to a round of this warp's output
 *  tiles from tile @p first, those under @p depth_tiles. */
NUMKONG_DEVICE void nk_attention_add_stashed_ampere_(nk_fui32_t output[][4], nk_f32_t const *combined, unsigned slot,
                                                     unsigned first, unsigned depth_tiles, nk_f32_t const factor[2]) {
    unsigned const lane = threadIdx.x & 31;
#pragma unroll nk_attention_merge_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_merge_tiles_ampere_k; ++tile) {
        if (first + tile >= depth_tiles) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            output[first + tile][element].f = fmaf(
                combined[((slot * nk_attention_merge_tiles_ampere_k + tile) * 4 + element) * 32 + lane],
                factor[element >> 1], output[first + tile][element].f);
    }
}

/** Writes row half @p half of this lane's output tiles, times @p factor, to the first @p depth
 *  channels of @p destination. */
NUMKONG_DEVICE void nk_attention_store_output_ampere_(nk_f32_t *destination, nk_fui32_t const output[][4],
                                                      unsigned half, unsigned max_tiles, nk_size_t depth,
                                                      nk_f32_t factor) {
    unsigned const quad = threadIdx.x & 3;
#pragma unroll nk_attention_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_tiles_ampere_k; ++tile) {
        if (tile >= max_tiles) continue;
#pragma unroll 2
        for (unsigned element = 0; element != 2; ++element) {
            unsigned const column = tile * 8 + quad * 2 + element;
            if (column < depth) destination[column] = output[tile][half * 2 + element].f * factor;
        }
    }
}

/** Folds the maxima and sums that warps 1-3 left in @p statistics into warp 0's @p row_max and
 *  @p row_sum, rescales its @p output, and gives in @p factors each stashed output's weight. */
NUMKONG_DEVICE void nk_attention_merge_statistics_ampere_(nk_f32_t const *statistics, unsigned max_tiles,
                                                          nk_fui32_t output[][4], nk_f32_t row_max[2],
                                                          nk_f32_t row_sum[2], nk_f32_t factors[3][2]) {
    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 31;
    nk_f32_t merged_max[2] = {row_max[0], row_max[1]};
#pragma unroll 3
    for (unsigned other = 0; other != 3; ++other)
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half)
            merged_max[half] = fmaxf(merged_max[half], statistics[((other * 2 + half) * 2 + 0) * 32 + lane]);
    nk_f32_t subtrahend[2], own_factor[2];
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        subtrahend[half] = merged_max[half] == negative_infinity ? 0.0f : merged_max[half];
        own_factor[half] = nk_f32_exp2_cuda_(row_max[half] - subtrahend[half]);
        row_sum[half] *= own_factor[half];
        row_max[half] = merged_max[half];
    }
    nk_attention_rescale_ampere_(output, max_tiles, max_tiles, own_factor);
#pragma unroll 3
    for (unsigned other = 0; other != 3; ++other)
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            factors[other][half] = nk_f32_exp2_cuda_(statistics[((other * 2 + half) * 2 + 0) * 32 + lane] -
                                                     subtrahend[half]);
            row_sum[half] += statistics[((other * 2 + half) * 2 + 1) * 32 + lane] * factors[other][half];
        }
}

/** Merges the warps of a position split into warp 0 through @p shared, in rounds of a narrow head's
 *  tiles so that a wide head needs no more memory than a narrow one; true on warp 0 alone. */
NUMKONG_DEVICE int nk_attention_merge_warps_ampere_(nk_byte_t *shared, unsigned max_tiles, unsigned depth_tiles,
                                                    nk_fui32_t output[][4], nk_f32_t row_max[2], nk_f32_t row_sum[2]) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    nk_f32_t *combined = (nk_f32_t *)shared;
    nk_f32_t *statistics = combined + 3 * nk_attention_merge_tiles_ampere_k * 128;
    nk_f32_t factors[3][2];
    // Warps 1-3 hand their states to warp 0 in the retired panel buffers.
    __syncthreads();
    if (warp != 0)
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            statistics[(((warp - 1) * 2 + half) * 2 + 0) * 32 + lane] = row_max[half];
            statistics[(((warp - 1) * 2 + half) * 2 + 1) * 32 + lane] = row_sum[half];
        }
#pragma unroll nk_attention_merge_rounds_ampere_k
    for (unsigned round = 0; round != nk_attention_merge_rounds_ampere_k; ++round) {
        unsigned const first = round * nk_attention_merge_tiles_ampere_k;
        if (first >= max_tiles) continue;
        if (first != 0) __syncthreads();
        if (warp != 0) nk_attention_stash_output_ampere_(combined, output, warp - 1, first, depth_tiles);
        __syncthreads();
        if (warp == 0 && first == 0)
            nk_attention_merge_statistics_ampere_(statistics, max_tiles, output, row_max, row_sum, factors);
        if (warp == 0)
#pragma unroll 3
            for (unsigned other = 0; other != 3; ++other)
                nk_attention_add_stashed_ampere_(output, combined, other, first, depth_tiles, factors[other]);
    }
    return warp == 0;
}

/**
 *  @brief Merges the warps of a position split, then writes the rows' outputs and log-sum-exps.
 *  @param[in] unit What the dtype's weights add for a probability of one, the log-sum-exp's unit.
 *  @param[in] output_scale What multiplies every output after the partition divides it.
 */
NUMKONG_DEVICE void nk_attention_finish_ampere_(nk_attention_split_t split, nk_attention_frame_ampere_t const *frame,
                                                unsigned max_tiles, nk_fui32_t output[][4], nk_f32_t row_max[2],
                                                nk_f32_t row_sum[2], nk_f32_t unit, nk_f32_t output_scale,
                                                nk_byte_t *shared, nk_attention_arguments_t const *arguments,
                                                nk_attention_work_t const *work) {
    unsigned const lane = threadIdx.x & 31, group = lane >> 2, quad = lane & 3;
    unsigned const depth_tiles = frame->depth_tiles;
    nk_size_t const depth = arguments->depth;
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        row_sum[half] += __shfl_xor_sync(0xFFFFFFFFu, row_sum[half], 1);
        row_sum[half] += __shfl_xor_sync(0xFFFFFFFFu, row_sum[half], 2);
    }

    if (split == nk_attention_split_positions_k &&
        !nk_attention_merge_warps_ampere_(shared, max_tiles, depth_tiles, output, row_max, row_sum))
        return;

    // The partition divides first, so an output scale near F32's smallest keeps its outputs
    nk_f32_t const inverses[2] = {row_sum[0] > 0 ? 1.0f / row_sum[0] : 0.0f, row_sum[1] > 0 ? 1.0f / row_sum[1] : 0.0f};
    nk_attention_rescale_ampere_(output, max_tiles, depth_tiles, inverses);
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        unsigned const local = frame->warp_row_base + group + half * 8;
        if (local >= work->row_count) continue;
        nk_attention_store_output_ampere_(nk_attention_output_row_simt_(arguments, work, local), output, half,
                                          max_tiles, depth, output_scale);
        nk_f32_t *const log_sum_exp_slot = quad == 0 ? nk_attention_log_sum_exp_slot_simt_(arguments, work, local)
                                                     : NUMKONG_NULL;
        if (log_sum_exp_slot) *log_sum_exp_slot = nk_attention_log_sum_exp_simt_(row_max[half], row_sum[half], unit);
    }
}

/** Scores this warp's rows against the chunk's position groups into @p tile_scores, taking Q from
 *  @p query_registers when @p queries_in_registers and from shared memory otherwise. */
NUMKONG_DEVICE void nk_attention_chunk_scores_bf16_ampere_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, int queries_in_registers,
    nk_u32_t const query_registers[nk_attention_query_steps_ampere_k][8], unsigned query_row,
    nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31;
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
        if (tile >= 2 * groups) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) tile_scores[tile][element].u = 0;
    }
    unsigned const key_row = frame->chunk_offset + (lane & 7) + (lane >> 4) * 8;
    unsigned const key_column = ((lane >> 3) & 1) * 16;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_ampere_k
        for (unsigned step = 0; step != nk_attention_query_steps_ampere_k; ++step) {
            if (step >= frame->depth_steps) continue;
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                nk_u32_t keys[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                              step * 32 + key_column),
                    keys);
                nk_attention_scores_bf16_ampere_(tile_scores + position_group * 2, query_registers[step], keys);
            }
        }
    }
    else {
        for (unsigned step = 0; step < frame->depth_steps; ++step) {
            nk_u32_t fragment[4], query[8];
            nk_load_matrices_x4_ampere_(
                nk_shared_address_ampere_(frame->queries_shared + query_row * frame->row_stride + step * 32 +
                                          (lane >> 4) * 16),
                fragment);
            nk_attention_query_copy_ampere_(fragment, query);
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                nk_u32_t keys[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                              step * 32 + key_column),
                    keys);
                nk_attention_scores_bf16_ampere_(tile_scores + position_group * 2, query, keys);
            }
        }
    }
}

/**
 *  @brief One @c bf16 work item on one block: scores, online softmax and P · V over every panel its
 *      rows see, then the output.
 *  @param[in] width Panel width and where Q fragments live, see @c nk_attention_width_t.
 *  @param[in] mask Whether chunks crossing the band's edges mask their scores, see
 *      @c nk_attention_mask_t; chunks past the segment's keys always do.
 *  @param[in] split Whether warps own rows or positions, see @c nk_attention_split_t.
 */
NUMKONG_DEVICE void nk_attention_block_bf16_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                    nk_attention_split_t split,
                                                    nk_attention_arguments_t const *arguments,
                                                    nk_attention_work_t const *work, unsigned char *shared) {

    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 31;
    nk_attention_frame_ampere_t const frame = nk_attention_frame_ampere_(
        width, mask, split, 2, (unsigned)nk_attention_row_bytes_simt_(nk_bf16_k, arguments->depth), arguments, work,
        shared);
    unsigned const groups = split == nk_attention_split_positions_k ? 1 : frame.panel / nk_attention_group_ampere_k;
    unsigned const max_tiles = width == nk_attention_width_128_k ? nk_attention_narrow_depth_ampere_k / 8
                                                                 : nk_attention_tiles_ampere_k;
    // Retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    if (frame.panel_first < frame.panel_end)
        nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, (nk_size_t)frame.panel_first * frame.panel,
                                        frame.panel, frame.row_bytes);
    nk_commit_async_ampere_();

    nk_attention_stage_queries_b16_simt_(arguments, work, frame.queries_shared, frame.block_rows, frame.row_stride,
                                         frame.depth_padded, nk_warp_lanes_cuda_());
    __syncthreads();

    nk_u32_t query_registers[nk_attention_query_steps_ampere_k][8];
    unsigned const query_row = frame.warp_row_base + (lane & 7) + ((lane >> 3) & 1) * 8;
    int const queries_in_registers = width == nk_attention_width_128_k;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_ampere_k
        for (unsigned step = 0; step != nk_attention_query_steps_ampere_k; ++step)
            if (step < frame.depth_steps) {
                nk_u32_t fragment[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame.queries_shared + query_row * frame.row_stride + step * 32 +
                                              (lane >> 4) * 16),
                    fragment);
                nk_attention_query_copy_ampere_(fragment, query_registers[step]);
            }
    }

    nk_f32_t row_max[2] = {negative_infinity, negative_infinity}, row_sum[2] = {0, 0};
    nk_fui32_t output[nk_attention_tiles_ampere_k][4];
#pragma unroll nk_attention_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_tiles_ampere_k; ++tile) {
        if (tile >= max_tiles) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) output[tile][element].u = 0;
    }
    nk_f32_t const scale2 = arguments->scale2 * arguments->score_scale;

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_wait_async_ampere_(0);
        // K has landed, and every warp is done with the V buffer this refills.
        __syncthreads();
        nk_size_t const panel_position = (nk_size_t)panel_index * frame.panel;
        nk_attention_stage_rows_ampere_(frame.values_shared, frame.values_plane, panel_position, frame.panel,
                                        frame.row_bytes);
        nk_commit_async_ampere_();

        unsigned const chunk_begin = (unsigned)panel_position + frame.chunk_offset;
        nk_diagonal_band_coverage_t const coverage = nk_attention_tile_coverage_simt_(
            frame.band, frame.warp_first, frame.warp_rows, chunk_begin, groups * nk_attention_group_ampere_k,
            frame.length);
        int const active = coverage != nk_diagonal_band_outside_k;
        nk_u32_t probabilities[4][4];
        nk_f32_t correction[2] = {1.0f, 1.0f};
        if (active) {
            nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4];
            nk_attention_chunk_scores_bf16_ampere_(&frame, groups, queries_in_registers, query_registers, query_row,
                                                   tile_scores);

            nk_attention_softmax_ampere_(nk_cross_epilogue_f32_k, tile_scores, &frame, groups, work, scale2, coverage,
                                         chunk_begin, row_max, row_sum, correction);
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
#pragma unroll 2
                for (unsigned half = 0; half != 2; ++half) {
                    nk_f32_t const four[4] = {tile_scores[position_group * 2][half * 2].f,
                                              tile_scores[position_group * 2][half * 2 + 1].f,
                                              tile_scores[position_group * 2 + 1][half * 2].f,
                                              tile_scores[position_group * 2 + 1][half * 2 + 1].f};
                    nk_u32_t packed[2];
                    nk_attention_weights_bf16_ampere_(four, packed, &row_sum[half]);
                    probabilities[position_group][half] = packed[0];
                    probabilities[position_group][half + 2] = packed[1];
                }
            }
            nk_attention_rescale_ampere_(output, max_tiles, frame.depth_tiles, correction);
        }

        nk_wait_async_ampere_(0);
        // V has landed, and every warp is done with the K buffer this refills.
        __syncthreads();
        if (panel_index + 1 < frame.panel_end)
            nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, panel_position + frame.panel,
                                            frame.panel, frame.row_bytes);
        nk_commit_async_ampere_();
        if (!active) continue;

#pragma unroll nk_attention_tiles_ampere_k / 2
        for (unsigned pair = 0; pair != nk_attention_tiles_ampere_k / 2; ++pair) {
            if (pair >= max_tiles / 2 || pair * 2 >= frame.depth_tiles) continue;
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                unsigned const value_row = frame.chunk_offset + position_group * 16 + (lane & 7) +
                                           ((lane >> 3) & 1) * 8;
                nk_u32_t values[4];
                nk_load_matrices_x4_transposed_ampere_(
                    nk_shared_address_ampere_(frame.values_shared + value_row * frame.value_stride + pair * 32 +
                                              (lane >> 4) * 16),
                    values);
                nk_mma_bf16_ampere_(output[pair * 2], probabilities[position_group], values[0], values[1]);
                nk_mma_bf16_ampere_(output[pair * 2 + 1], probabilities[position_group], values[2], values[3]);
            }
        }
    }

    nk_attention_finish_ampere_(split, &frame, max_tiles, output, row_max, row_sum,
                                nk_attention_weight_unit_bf16_ampere_(), arguments->output_scale, shared, arguments,
                                work);
}

/** Scores this warp's rows against the chunk's position groups into @p tile_scores, taking Q from
 *  @p query_registers when @p queries_in_registers and from shared memory otherwise. */
NUMKONG_DEVICE void nk_attention_chunk_scores_f16_ampere_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, int queries_in_registers,
    nk_u32_t const query_registers[nk_attention_query_steps_ampere_k][8], unsigned query_row,
    nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31;
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
        if (tile >= 2 * groups) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) tile_scores[tile][element].u = 0;
    }
    unsigned const key_row = frame->chunk_offset + (lane & 7) + (lane >> 4) * 8;
    unsigned const key_column = ((lane >> 3) & 1) * 16;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_ampere_k
        for (unsigned step = 0; step != nk_attention_query_steps_ampere_k; ++step) {
            if (step >= frame->depth_steps) continue;
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                nk_u32_t keys[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                              step * 32 + key_column),
                    keys);
                nk_attention_scores_f16_ampere_(tile_scores + position_group * 2, query_registers[step], keys);
            }
        }
    }
    else {
        for (unsigned step = 0; step < frame->depth_steps; ++step) {
            nk_u32_t fragment[4], query[8];
            nk_load_matrices_x4_ampere_(
                nk_shared_address_ampere_(frame->queries_shared + query_row * frame->row_stride + step * 32 +
                                          (lane >> 4) * 16),
                fragment);
            nk_attention_query_copy_ampere_(fragment, query);
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                nk_u32_t keys[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                              step * 32 + key_column),
                    keys);
                nk_attention_scores_f16_ampere_(tile_scores + position_group * 2, query, keys);
            }
        }
    }
}

/**
 *  @brief One @c f16 work item on one block: scores, online softmax and P · V over every panel its
 *      rows see, then the output.
 *  @param[in] width Panel width and where Q fragments live, see @c nk_attention_width_t.
 *  @param[in] mask Whether chunks crossing the band's edges mask their scores, see
 *      @c nk_attention_mask_t; chunks past the segment's keys always do.
 *  @param[in] split Whether warps own rows or positions, see @c nk_attention_split_t.
 */
NUMKONG_DEVICE void nk_attention_block_f16_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                   nk_attention_split_t split,
                                                   nk_attention_arguments_t const *arguments,
                                                   nk_attention_work_t const *work, unsigned char *shared) {

    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 31;
    nk_attention_frame_ampere_t const frame = nk_attention_frame_ampere_(
        width, mask, split, 2, (unsigned)nk_attention_row_bytes_simt_(nk_f16_k, arguments->depth), arguments, work,
        shared);
    unsigned const groups = split == nk_attention_split_positions_k ? 1 : frame.panel / nk_attention_group_ampere_k;
    unsigned const max_tiles = width == nk_attention_width_128_k ? nk_attention_narrow_depth_ampere_k / 8
                                                                 : nk_attention_tiles_ampere_k;
    // Retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    if (frame.panel_first < frame.panel_end)
        nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, (nk_size_t)frame.panel_first * frame.panel,
                                        frame.panel, frame.row_bytes);
    nk_commit_async_ampere_();

    nk_attention_stage_queries_b16_simt_(arguments, work, frame.queries_shared, frame.block_rows, frame.row_stride,
                                         frame.depth_padded, nk_warp_lanes_cuda_());
    __syncthreads();

    nk_u32_t query_registers[nk_attention_query_steps_ampere_k][8];
    unsigned const query_row = frame.warp_row_base + (lane & 7) + ((lane >> 3) & 1) * 8;
    int const queries_in_registers = width == nk_attention_width_128_k;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_ampere_k
        for (unsigned step = 0; step != nk_attention_query_steps_ampere_k; ++step)
            if (step < frame.depth_steps) {
                nk_u32_t fragment[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame.queries_shared + query_row * frame.row_stride + step * 32 +
                                              (lane >> 4) * 16),
                    fragment);
                nk_attention_query_copy_ampere_(fragment, query_registers[step]);
            }
    }

    nk_f32_t row_max[2] = {negative_infinity, negative_infinity}, row_sum[2] = {0, 0};
    nk_fui32_t output[nk_attention_tiles_ampere_k][4];
#pragma unroll nk_attention_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_tiles_ampere_k; ++tile) {
        if (tile >= max_tiles) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) output[tile][element].u = 0;
    }
    nk_f32_t const scale2 = arguments->scale2 * arguments->score_scale;

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_wait_async_ampere_(0);
        // K has landed, and every warp is done with the V buffer this refills.
        __syncthreads();
        nk_size_t const panel_position = (nk_size_t)panel_index * frame.panel;
        nk_attention_stage_rows_ampere_(frame.values_shared, frame.values_plane, panel_position, frame.panel,
                                        frame.row_bytes);
        nk_commit_async_ampere_();

        unsigned const chunk_begin = (unsigned)panel_position + frame.chunk_offset;
        nk_diagonal_band_coverage_t const coverage = nk_attention_tile_coverage_simt_(
            frame.band, frame.warp_first, frame.warp_rows, chunk_begin, groups * nk_attention_group_ampere_k,
            frame.length);
        int const active = coverage != nk_diagonal_band_outside_k;
        nk_u32_t probabilities[4][4];
        nk_f32_t correction[2] = {1.0f, 1.0f};
        if (active) {
            nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4];
            nk_attention_chunk_scores_f16_ampere_(&frame, groups, queries_in_registers, query_registers, query_row,
                                                  tile_scores);

            nk_attention_softmax_ampere_(nk_cross_epilogue_f32_k, tile_scores, &frame, groups, work, scale2, coverage,
                                         chunk_begin, row_max, row_sum, correction);
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
#pragma unroll 2
                for (unsigned half = 0; half != 2; ++half) {
                    nk_f32_t const four[4] = {tile_scores[position_group * 2][half * 2].f,
                                              tile_scores[position_group * 2][half * 2 + 1].f,
                                              tile_scores[position_group * 2 + 1][half * 2].f,
                                              tile_scores[position_group * 2 + 1][half * 2 + 1].f};
                    nk_u32_t packed[2];
                    nk_attention_weights_f16_ampere_(four, packed, &row_sum[half]);
                    probabilities[position_group][half] = packed[0];
                    probabilities[position_group][half + 2] = packed[1];
                }
            }
            nk_attention_rescale_ampere_(output, max_tiles, frame.depth_tiles, correction);
        }

        nk_wait_async_ampere_(0);
        // V has landed, and every warp is done with the K buffer this refills.
        __syncthreads();
        if (panel_index + 1 < frame.panel_end)
            nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, panel_position + frame.panel,
                                            frame.panel, frame.row_bytes);
        nk_commit_async_ampere_();
        if (!active) continue;

#pragma unroll nk_attention_tiles_ampere_k / 2
        for (unsigned pair = 0; pair != nk_attention_tiles_ampere_k / 2; ++pair) {
            if (pair >= max_tiles / 2 || pair * 2 >= frame.depth_tiles) continue;
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                unsigned const value_row = frame.chunk_offset + position_group * 16 + (lane & 7) +
                                           ((lane >> 3) & 1) * 8;
                nk_u32_t values[4];
                nk_load_matrices_x4_transposed_ampere_(
                    nk_shared_address_ampere_(frame.values_shared + value_row * frame.value_stride + pair * 32 +
                                              (lane >> 4) * 16),
                    values);
                nk_mma_f16_ampere_(output[pair * 2], probabilities[position_group], values[0], values[1]);
                nk_mma_f16_ampere_(output[pair * 2 + 1], probabilities[position_group], values[2], values[3]);
            }
        }
    }

    nk_attention_finish_ampere_(split, &frame, max_tiles, output, row_max, row_sum,
                                nk_attention_weight_unit_f16_ampere_(), arguments->output_scale, shared, arguments,
                                work);
}

/** Scores this warp's rows against the chunk's position groups into @p tile_scores, converting
 *  Q from shared memory at every step. */
NUMKONG_DEVICE void nk_attention_chunk_scores_e4m3_ampere_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, unsigned query_row,
    nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31;
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
        if (tile >= 2 * groups) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) tile_scores[tile][element].u = 0;
    }
    unsigned const key_row = frame->chunk_offset + (lane & 7) + (lane >> 4) * 8;
    unsigned const key_column = ((lane >> 3) & 1) * 16;
    // Converted queries are twice the size, so they are reread from shared memory.
    for (unsigned step = 0; step < frame->depth_steps; ++step) {
        nk_u32_t fragment[4], query[8];
        nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(frame->queries_shared + query_row * frame->row_stride +
                                                              step * 32 + (lane >> 4) * 16),
                                    fragment);
        nk_attention_query_e4m3_ampere_(fragment, query);
#pragma unroll nk_attention_position_groups_ampere_k
        for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
            if (position_group >= groups) continue;
            nk_u32_t keys[4];
            nk_load_matrices_x4_ampere_(
                nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                          step * 32 + key_column),
                keys);
            nk_attention_scores_e4m3_ampere_(tile_scores + position_group * 2, query, keys);
        }
    }
}

/**
 *  @brief One E4M3 work item on one block, the codes of Q, K and V converted to F16 for F16 MMAs.
 *  @sa nk_attention_block_bf16_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_block_e4m3_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                    nk_attention_split_t split,
                                                    nk_attention_arguments_t const *arguments,
                                                    nk_attention_work_t const *work, unsigned char *shared) {

    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 31;
    nk_attention_frame_ampere_t const frame = nk_attention_frame_ampere_(
        width, mask, split, 1, (unsigned)nk_attention_row_bytes_simt_(nk_e4m3_k, arguments->depth), arguments, work,
        shared);
    unsigned const groups = split == nk_attention_split_positions_k ? 1 : frame.panel / nk_attention_group_ampere_k;
    unsigned const max_tiles = width == nk_attention_width_128_k ? nk_attention_narrow_depth_ampere_k / 8
                                                                 : nk_attention_tiles_ampere_k;
    // Retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    if (frame.panel_first < frame.panel_end)
        nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, (nk_size_t)frame.panel_first * frame.panel,
                                        frame.panel, frame.row_bytes);
    nk_commit_async_ampere_();

    nk_attention_stage_queries_b8_simt_(arguments, work, frame.queries_shared, frame.block_rows, frame.row_stride,
                                        frame.depth_padded, nk_warp_lanes_cuda_());
    __syncthreads();

    unsigned const query_row = frame.warp_row_base + (lane & 7) + ((lane >> 3) & 1) * 8;
    nk_f32_t row_max[2] = {negative_infinity, negative_infinity}, row_sum[2] = {0, 0};
    nk_fui32_t output[nk_attention_tiles_ampere_k][4];
#pragma unroll nk_attention_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_tiles_ampere_k; ++tile) {
        if (tile >= max_tiles) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) output[tile][element].u = 0;
    }
    nk_f32_t const scale2 = arguments->scale2 * arguments->score_scale;

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_wait_async_ampere_(0);
        // K has landed, and every warp is done with the V buffer this refills.
        __syncthreads();
        nk_size_t const panel_position = (nk_size_t)panel_index * frame.panel;
        nk_attention_stage_columns_ampere_(frame.values_shared, frame.values_plane, frame.positions_padded,
                                           panel_position, frame.panel, frame.depth_padded);
        nk_commit_async_ampere_();

        unsigned const chunk_begin = (unsigned)panel_position + frame.chunk_offset;
        nk_diagonal_band_coverage_t const coverage = nk_attention_tile_coverage_simt_(
            frame.band, frame.warp_first, frame.warp_rows, chunk_begin, groups * nk_attention_group_ampere_k,
            frame.length);
        int const active = coverage != nk_diagonal_band_outside_k;
        nk_u32_t probabilities[4][4];
        nk_f32_t correction[2] = {1.0f, 1.0f};
        if (active) {
            nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4];
            nk_attention_chunk_scores_e4m3_ampere_(&frame, groups, query_row, tile_scores);

            nk_attention_softmax_ampere_(nk_cross_epilogue_f32_k, tile_scores, &frame, groups, work, scale2, coverage,
                                         chunk_begin, row_max, row_sum, correction);
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
#pragma unroll 2
                for (unsigned half = 0; half != 2; ++half) {
                    nk_f32_t const four[4] = {tile_scores[position_group * 2][half * 2].f,
                                              tile_scores[position_group * 2][half * 2 + 1].f,
                                              tile_scores[position_group * 2 + 1][half * 2].f,
                                              tile_scores[position_group * 2 + 1][half * 2 + 1].f};
                    nk_u32_t packed[2];
                    nk_attention_weights_f16_ampere_(four, packed, &row_sum[half]);
                    probabilities[position_group][half] = packed[0];
                    probabilities[position_group][half + 2] = packed[1];
                }
            }
            nk_attention_rescale_ampere_(output, max_tiles, frame.depth_tiles, correction);
        }

        nk_wait_async_ampere_(0);
        // V has landed, and every warp is done with the K buffer this refills.
        __syncthreads();
        if (panel_index + 1 < frame.panel_end)
            nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, panel_position + frame.panel,
                                            frame.panel, frame.row_bytes);
        nk_commit_async_ampere_();
        if (!active) continue;

        // A 16-byte chunk per depth row: both halves of a k16 step in F16.
#pragma unroll nk_attention_tiles_ampere_k / 4
        for (unsigned quartet = 0; quartet != nk_attention_tiles_ampere_k / 4; ++quartet) {
            if (quartet >= max_tiles / 4 || quartet * 4 >= frame.depth_tiles) continue;
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                nk_u32_t values[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame.values_shared + nk_swizzled_offset_xor_line_simt_(
                                                                        quartet * 32 + lane,
                                                                        frame.chunk_offset + position_group * 16,
                                                                        frame.value_stride)),
                    values);
#pragma unroll 4
                for (unsigned index = 0; index != 4; ++index) {
                    unsigned const tile = quartet * 4 + index;
                    nk_u32_t low, high;
                    nk_e4m3x4_to_f16x4_ampere_(values[index], &low, &high);
                    nk_mma_f16_ampere_(output[tile], probabilities[position_group], low, high);
                }
            }
        }
    }

    nk_attention_finish_ampere_(split, &frame, max_tiles, output, row_max, row_sum,
                                nk_attention_weight_unit_f16_ampere_(), arguments->output_scale, shared, arguments,
                                work);
}

/** Scores this warp's rows against the chunk's position groups into @p tile_scores, taking Q from
 *  @p query_registers when @p queries_in_registers and from shared memory otherwise. */
NUMKONG_DEVICE void nk_attention_chunk_scores_i8_ampere_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, int queries_in_registers,
    nk_u32_t const query_registers[nk_attention_query_steps_ampere_k][8], unsigned query_row,
    nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31;
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
        if (tile >= 2 * groups) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) tile_scores[tile][element].u = 0;
    }
    unsigned const key_row = frame->chunk_offset + (lane & 7) + (lane >> 4) * 8;
    unsigned const key_column = ((lane >> 3) & 1) * 16;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_ampere_k
        for (unsigned step = 0; step != nk_attention_query_steps_ampere_k; ++step) {
            if (step >= frame->depth_steps) continue;
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                nk_u32_t keys[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                              step * 32 + key_column),
                    keys);
                nk_attention_scores_i8_ampere_(tile_scores + position_group * 2, query_registers[step], keys);
            }
        }
    }
    else {
        for (unsigned step = 0; step < frame->depth_steps; ++step) {
            nk_u32_t fragment[4], query[8];
            nk_load_matrices_x4_ampere_(
                nk_shared_address_ampere_(frame->queries_shared + query_row * frame->row_stride + step * 32 +
                                          (lane >> 4) * 16),
                fragment);
            nk_attention_query_copy_ampere_(fragment, query);
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
                nk_u32_t keys[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                              step * 32 + key_column),
                    keys);
                nk_attention_scores_i8_ampere_(tile_scores + position_group * 2, query, keys);
            }
        }
    }
}

/** Adds the P · V products of depth quartet @p quartet to @p output over every position group. */
NUMKONG_DEVICE void nk_attention_quartet_values_i8_ampere_(nk_attention_frame_ampere_t const *frame, unsigned groups,
                                                           unsigned quartet, nk_u32_t const probabilities[4][4],
                                                           nk_f32_t const correction[2], nk_fui32_t output[][4]) {
    unsigned const lane = threadIdx.x & 31;
#pragma unroll nk_attention_position_groups_ampere_k
    for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
        if (position_group >= groups) continue;
        nk_u32_t values[4];
        nk_load_matrices_x4_ampere_(
            nk_shared_address_ampere_(frame->values_shared +
                                      nk_swizzled_offset_xor_line_simt_(quartet * 32 + lane,
                                                                        frame->chunk_offset + position_group * 16,
                                                                        frame->value_stride)),
            values);
#pragma unroll 4
        for (unsigned index = 0; index != 4; ++index) {
            unsigned const tile = quartet * 4 + index;
            nk_fui32_t sums[4] = {{0}, {0}, {0}, {0}};
            nk_mma_u8i8_ampere_(sums, probabilities[0], values[index], 0);
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                output[tile][element].f = fmaf(output[tile][element].f, correction[element >> 1],
                                               (nk_f32_t)sums[element].i);
        }
    }
}

/** Adds the P · V products of depth pair @p pair to @p output over every position group. */
NUMKONG_DEVICE void nk_attention_pair_values_i8_ampere_(nk_attention_frame_ampere_t const *frame, unsigned groups,
                                                        unsigned pair, nk_u32_t const probabilities[4][4],
                                                        nk_f32_t const correction[2], nk_fui32_t output[][4]) {
    unsigned const lane = threadIdx.x & 31;
    unsigned const value_row = pair * 16 + (lane & 7) + (lane >> 4) * 8;
    nk_u32_t values[2][4];
#pragma unroll nk_attention_position_groups_ampere_k / 2
    for (unsigned step = 0; step != nk_attention_position_groups_ampere_k / 2; ++step) {
        if (step >= groups / 2) continue;
        nk_load_matrices_x4_ampere_(
            nk_shared_address_ampere_(
                frame->values_shared +
                nk_swizzled_offset_xor_line_simt_(value_row, step * 32 + ((lane >> 3) & 1) * 16, frame->value_stride)),
            values[step]);
    }
    nk_fui32_t sums[2][4] = {{{0}, {0}, {0}, {0}}, {{0}, {0}, {0}, {0}}};
#pragma unroll nk_attention_position_groups_ampere_k / 2
    for (unsigned step = 0; step != nk_attention_position_groups_ampere_k / 2; ++step) {
        if (step >= groups / 2) continue;
        nk_mma_u8i8_ampere_(sums[0], probabilities[step], values[step][0], values[step][1]);
        nk_mma_u8i8_ampere_(sums[1], probabilities[step], values[step][2], values[step][3]);
    }
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            output[pair * 2 + tile][element].f = fmaf(output[pair * 2 + tile][element].f, correction[element >> 1],
                                                      (nk_f32_t)sums[tile][element].i);
}

/**
 *  @brief One I8 work item on one block: exact integer scores, U8 probabilities, and P · V sums
 *      converted per panel.
 *  @sa nk_attention_block_bf16_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_block_i8_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                  nk_attention_split_t split, nk_attention_arguments_t const *arguments,
                                                  nk_attention_work_t const *work, unsigned char *shared) {

    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 31;
    nk_attention_frame_ampere_t const frame = nk_attention_frame_ampere_(
        width, mask, split, 1, (unsigned)nk_attention_row_bytes_simt_(nk_i8_k, arguments->depth), arguments, work,
        shared);
    unsigned const groups = split == nk_attention_split_positions_k ? 1 : frame.panel / nk_attention_group_ampere_k;
    unsigned const max_tiles = width == nk_attention_width_128_k ? nk_attention_narrow_depth_ampere_k / 8
                                                                 : nk_attention_tiles_ampere_k;
    // Retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    if (frame.panel_first < frame.panel_end)
        nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, (nk_size_t)frame.panel_first * frame.panel,
                                        frame.panel, frame.row_bytes);
    nk_commit_async_ampere_();

    nk_attention_stage_queries_b8_simt_(arguments, work, frame.queries_shared, frame.block_rows, frame.row_stride,
                                        frame.depth_padded, nk_warp_lanes_cuda_());
    __syncthreads();

    nk_u32_t query_registers[nk_attention_query_steps_ampere_k][8];
    unsigned const query_row = frame.warp_row_base + (lane & 7) + ((lane >> 3) & 1) * 8;
    int const queries_in_registers = width == nk_attention_width_128_k;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_ampere_k
        for (unsigned step = 0; step != nk_attention_query_steps_ampere_k; ++step)
            if (step < frame.depth_steps) {
                nk_u32_t fragment[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame.queries_shared + query_row * frame.row_stride + step * 32 +
                                              (lane >> 4) * 16),
                    fragment);
                nk_attention_query_copy_ampere_(fragment, query_registers[step]);
            }
    }

    nk_f32_t row_max[2] = {negative_infinity, negative_infinity}, row_sum[2] = {0, 0};
    nk_fui32_t output[nk_attention_tiles_ampere_k][4];
#pragma unroll nk_attention_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_tiles_ampere_k; ++tile) {
        if (tile >= max_tiles) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) output[tile][element].u = 0;
    }
    nk_f32_t const scale2 = arguments->scale2 * arguments->score_scale;

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_wait_async_ampere_(0);
        // K has landed, and every warp is done with the V buffer this refills.
        __syncthreads();
        nk_size_t const panel_position = (nk_size_t)panel_index * frame.panel;
        nk_attention_stage_columns_ampere_(frame.values_shared, frame.values_plane, frame.positions_padded,
                                           panel_position, frame.panel, frame.depth_padded);
        nk_commit_async_ampere_();

        unsigned const chunk_begin = (unsigned)panel_position + frame.chunk_offset;
        nk_diagonal_band_coverage_t const coverage = nk_attention_tile_coverage_simt_(
            frame.band, frame.warp_first, frame.warp_rows, chunk_begin, groups * nk_attention_group_ampere_k,
            frame.length);
        int const active = coverage != nk_diagonal_band_outside_k;
        nk_u32_t probabilities[4][4];
        nk_f32_t correction[2] = {1.0f, 1.0f};
        if (active) {
            nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4];
            nk_attention_chunk_scores_i8_ampere_(&frame, groups, queries_in_registers, query_registers, query_row,
                                                 tile_scores);

            nk_attention_softmax_ampere_(nk_cross_epilogue_i32_to_f32_k, tile_scores, &frame, groups, work, scale2,
                                         coverage, chunk_begin, row_max, row_sum, correction);
#pragma unroll nk_attention_position_groups_ampere_k
            for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k;
                 ++position_group) {
                if (position_group >= groups) continue;
#pragma unroll 2
                for (unsigned half = 0; half != 2; ++half) {
                    nk_f32_t const four[4] = {tile_scores[position_group * 2][half * 2].f,
                                              tile_scores[position_group * 2][half * 2 + 1].f,
                                              tile_scores[position_group * 2 + 1][half * 2].f,
                                              tile_scores[position_group * 2 + 1][half * 2 + 1].f};
                    nk_u32_t packed[2];
                    nk_attention_weights_u8_ampere_(four, packed, &row_sum[half]);
                    probabilities[position_group >> 1][(position_group & 1) * 2 + half] = packed[0];
                }
            }
            if (groups == 1) probabilities[0][2] = probabilities[0][3] = 0;
        }

        nk_wait_async_ampere_(0);
        // V has landed, and every warp is done with the K buffer this refills.
        __syncthreads();
        if (panel_index + 1 < frame.panel_end)
            nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, panel_position + frame.panel,
                                            frame.panel, frame.row_bytes);
        nk_commit_async_ampere_();
        if (!active) continue;

        if (groups == 1) {
            // A 16-byte chunk per depth row: half a k32 step.
#pragma unroll nk_attention_tiles_ampere_k / 4
            for (unsigned quartet = 0; quartet != nk_attention_tiles_ampere_k / 4; ++quartet) {
                if (quartet >= max_tiles / 4 || quartet * 4 >= frame.depth_tiles) continue;
                nk_attention_quartet_values_i8_ampere_(&frame, groups, quartet, probabilities, correction, output);
            }
        }
        else {
#pragma unroll nk_attention_tiles_ampere_k / 2
            for (unsigned pair = 0; pair != nk_attention_tiles_ampere_k / 2; ++pair) {
                if (pair >= max_tiles / 2 || pair * 2 >= frame.depth_tiles) continue;
                nk_attention_pair_values_i8_ampere_(&frame, groups, pair, probabilities, correction, output);
            }
        }
    }

    nk_attention_finish_ampere_(split, &frame, max_tiles, output, row_max, row_sum,
                                nk_attention_weight_unit_u8_ampere_(), arguments->output_scale, shared, arguments,
                                work);
}

/** Bytes of dynamic shared memory the launch gave this block, which tells the backward kernels
 *  whether their launcher picked the tensor-core path. */
NUMKONG_DEVICE nk_u32_t nk_dynamic_shared_bytes_ampere_(void) {
    nk_u32_t bytes;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(bytes));
    return bytes;
}

/** Four UE4M3 scales, the lowest in the low byte, as two F16 pairs, the lower two first: exact, as
 *  F16 holds every UE4M3 value. */
NUMKONG_DEVICE void nk_ue4m3x4_to_f16x4_ampere_(nk_u32_t scales, nk_u32_t *low, nk_u32_t *high) {
    // The shifted codes are the scales times 2⁻⁸, which one F16 product by 2⁸ undoes exactly
    nk_e4m3x4_to_f16x4_ampere_(scales & 0x7F7F7F7Fu, low, high);
    *low = nk_f16x2_multiply_ampere_(*low, 0x5C005C00u), *high = nk_f16x2_multiply_ampere_(*high, 0x5C005C00u);
}

/** Up to four UE4M3 scales, one a byte, without their unused top bits and with each NaN one zeroed,
 *  so a V block of NaN scale weighs as zeros. */
NUMKONG_DEVICE nk_u32_t nk_ue4m3x4_nans_to_zeros_ampere_(nk_u32_t scales) {
    nk_u32_t const nan_bytes = ((scales & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
    return scales & 0x7F7F7F7Fu & ~(nan_bytes - (nan_bytes >> 7));
}

/** Stages the block's NVFP4 query rows as the pack lays out K rows: E2M1 codes, the UE4M3 scales
 *  of their 16-element blocks, then zeros. */
NUMKONG_DEVICE void nk_attention_stage_queries_nvfp4_ampere_(nk_attention_arguments_t const *arguments,
                                                             nk_attention_work_t const *work, nk_byte_t *queries,
                                                             unsigned rows, unsigned row_stride, unsigned row_bytes) {
    nk_size_t const depth = arguments->depth;
    for (unsigned index = threadIdx.x; index < rows * row_bytes; index += nk_attention_threads_k) {
        unsigned const local = index / row_bytes, byte = index - local * row_bytes;
        nk_byte_t code = 0;
        if (local < work->row_count) {
            nk_size_t const row = work->row_first + local;
            nk_size_t const token = work->query_first + row / work->heads_selected;
            nk_size_t const head = work->head_first + row % work->heads_selected;
            code = nk_attention_key_byte_nvfp4_simt_(
                arguments->queries + token * arguments->query_stride + head * depth / 2,
                arguments->query_scales + token * arguments->query_scales_stride + head * depth / 16, depth, byte);
        }
        queries[local * row_stride + byte] = code;
    }
}

/** The UE4M3 scales of the 4 fragment registers of depth step @p step that @c ldmatrix.x4 gives
 *  this lane from staged NVFP4 rows @p first and @p second, 8 codes from depth 8 · quad of each
 *  32-deep chunk: @p first then @p second for chunk 0, then for chunk 1, zero past the rows' last
 *  block so the codes there add nothing. */
NUMKONG_DEVICE nk_u32_t nk_attention_fragment_scales_nvfp4_ampere_(nk_byte_t const *first, nk_byte_t const *second,
                                                                   unsigned depth, unsigned step) {
    unsigned const blocks = depth / 16, block = step * 4 + ((threadIdx.x & 3) >> 1);
    nk_byte_t const *first_scales = first + depth / 2, *second_scales = second + depth / 2;
    nk_u32_t scales = 0;
    if (block < blocks) scales = first_scales[block] | ((nk_u32_t)second_scales[block] << 8);
    if (block + 2 < blocks)
        scales |= ((nk_u32_t)first_scales[block + 2] << 16) | ((nk_u32_t)second_scales[block + 2] << 24);
    return scales;
}

/** Bytes between the rows of a decoded K panel: whole 64-deep steps of F16, padded so the 8 rows an
 *  @c ldmatrix reads take 8 distinct bank groups. */
NUMKONG_CONSTEXPR unsigned nk_attention_decoded_stride_nvfp4_ampere_(nk_size_t depth) {
    return (unsigned)(nk_size_round_up_to_multiple_(depth, 64) * 2 + nk_attention_row_padding_ampere_k);
}

/** Adds 32-deep chunk @p chunk of an 8-position tile's scores to @p scores, the F16 B registers
 *  @p keys against the Q pairs @p query_pairs widened to F16. */
NUMKONG_DEVICE void nk_attention_chunk_mma_nvfp4_ampere_(nk_u32_t const query_pairs[4][4], unsigned chunk,
                                                         nk_u32_t const keys[4], nk_fui32_t scores[4]) {
#pragma unroll 2
    for (unsigned half = 0; half != 2; ++half) {
        nk_u32_t const fragment[4] = {query_pairs[chunk * 2][half], query_pairs[chunk * 2 + 1][half],
                                      query_pairs[chunk * 2][half + 2], query_pairs[chunk * 2 + 1][half + 2]};
        nk_mma_f16_ampere_(scores, fragment, keys[half], keys[half + 2]);
    }
}

/** Adds one 64-element depth step of Q · Kᵀ to @p tile_scores over every position group on F16
 *  MMAs, the codes of this lane's Q fragment @p query widened by table times their block scales,
 *  exact in F16, as the NVFP4 dots tile does; @p query_scales are the fragment's scales. K comes
 *  from @p decoded_keys as @c nk_attention_decode_keys_nvfp4_ampere_ widened it, or else is
 *  widened from the staged codes per fragment. */
NUMKONG_DEVICE void nk_attention_step_scores_nvfp4_ampere_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, unsigned depth, unsigned step, nk_u32_t const query[4],
    nk_u32_t query_scales, nk_byte_t const *decoded_keys,
    nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31;
    unsigned const key_row = frame->chunk_offset + (lane & 7) + (lane >> 4) * 8;
    unsigned const key_column = ((lane >> 3) & 1) * 16, scale_row = frame->chunk_offset + (lane >> 2);
    nk_u32_t query_low, query_high, query_pairs[4][4];
    nk_ue4m3x4_to_f16x4_ampere_(query_scales, &query_low, &query_high);
    nk_u32_t const query_pair_scales[4] = {query_low, query_low >> 16, query_high, query_high >> 16};
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index)
        nk_e2m1x8_scaled_to_f16x8_ampere_(query[index], query_pair_scales[index], query_pairs[index]);
    if (decoded_keys) {
        unsigned const decoded_stride = nk_attention_decoded_stride_nvfp4_ampere_(depth);
#pragma unroll nk_attention_position_groups_ampere_k
        for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
            if (position_group >= groups) continue;
#pragma unroll 4
            for (unsigned index = 0; index != 4; ++index) {
                unsigned const tile = index >> 1, chunk = index & 1;
                nk_u32_t keys[4];
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(decoded_keys +
                                              (position_group * 16 + tile * 8 + (lane & 7)) * decoded_stride +
                                              (step * 2 + chunk) * 64 + (lane >> 3) * 16),
                    keys);
                nk_attention_chunk_mma_nvfp4_ampere_(query_pairs, chunk, keys, tile_scores[position_group * 2 + tile]);
            }
        }
        return;
    }
#pragma unroll nk_attention_position_groups_ampere_k
    for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
        if (position_group >= groups) continue;
        nk_u32_t keys[4], key_low, key_high;
        nk_load_matrices_x4_ampere_(
            nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                      step * 32 + key_column),
            keys);
        nk_byte_t const *scales = frame->keys_shared + (scale_row + position_group * 16) * frame->row_stride;
        nk_ue4m3x4_to_f16x4_ampere_(
            nk_attention_fragment_scales_nvfp4_ampere_(scales, scales + 8 * frame->row_stride, depth, step), &key_low,
            &key_high);
        // K registers run tile by tile, the scales chunk by chunk
        nk_u32_t const key_pair_scales[4] = {key_low, key_high, key_low >> 16, key_high >> 16};
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 2
            for (unsigned chunk = 0; chunk != 2; ++chunk) {
                nk_u32_t key_pairs[4];
                nk_e2m1x8_scaled_to_f16x8_ampere_(keys[tile * 2 + chunk], key_pair_scales[tile * 2 + chunk], key_pairs);
                nk_attention_chunk_mma_nvfp4_ampere_(query_pairs, chunk, key_pairs,
                                                     tile_scores[position_group * 2 + tile]);
            }
    }
}

/**
 *  @brief Widens the staged NVFP4 K panel into @p decoded as exact F16, a row per position
 *      @c nk_attention_decoded_stride_nvfp4_ampere_ bytes apart, zero past the depth.
 *
 *  Each 32-deep chunk stores its 16 pairs transposed, depths 8q + 2w and 8q + 2w + 1 as pair 4w +
 *  q, so one @c ldmatrix.x4 gives the B fragments of both 16-deep MMAs that meet Q widened by
 *  @c nk_e2m1x8_scaled_to_f16x8_ampere_, whose step h takes pairs h and h + 2 of each register.
 */
NUMKONG_DEVICE void nk_attention_decode_keys_nvfp4_ampere_(nk_attention_frame_ampere_t const *frame, unsigned depth,
                                                           nk_byte_t *decoded) {
    unsigned const chunks = (unsigned)nk_size_divide_round_up_(depth, 64) * 2, units = frame->panel * chunks;
    unsigned const decoded_stride = nk_attention_decoded_stride_nvfp4_ampere_(depth), blocks = depth / 16;
    for (unsigned unit = threadIdx.x; unit < units; unit += nk_attention_threads_k) {
        // Neighbouring threads take neighbouring positions, so each store phase spans every bank.
        unsigned const position = unit % frame->panel;
        // Rotating chunks by octets of positions spreads their scale loads over twice the banks.
        unsigned const chunk = (unit / frame->panel + 2 * (position >> 3)) % chunks;
        nk_byte_t const *row = frame->keys_shared + position * frame->row_stride;
        nk_u32_t words[4] = {0, 0, 0, 0}, scales = 0;
        if (chunk * 2 < blocks) {
            uint4 const codes = *(uint4 const *)(row + chunk * 16);
            words[0] = codes.x, words[1] = codes.y, scales = row[depth / 2 + chunk * 2];
            if (chunk * 2 + 1 < blocks)
                words[2] = codes.z, words[3] = codes.w, scales |= (nk_u32_t)row[depth / 2 + chunk * 2 + 1] << 8;
        }
        nk_u32_t scale_pairs, unused;
        nk_ue4m3x4_to_f16x4_ampere_(scales, &scale_pairs, &unused);
        nk_u32_t pairs[4][4];
#pragma unroll 4
        for (unsigned quad = 0; quad != 4; ++quad)
            nk_e2m1x8_scaled_to_f16x8_ampere_(words[quad], quad < 2 ? scale_pairs : scale_pairs >> 16, pairs[quad]);
        nk_byte_t *destination = decoded + position * decoded_stride + chunk * 64;
#pragma unroll 4
        for (unsigned pair = 0; pair != 4; ++pair)
            *(uint4 *)(destination + pair * 16) = make_uint4(pairs[0][pair], pairs[1][pair], pairs[2][pair],
                                                             pairs[3][pair]);
    }
}

/**
 *  @brief Decodes the staged NVFP4 V panel into @p decoded as exact F16, a depth row of @p panel
 *      positions in order per 2 · @p panel bytes, its chunks in the 128-byte swizzle, so the 8 rows
 *      an @c ldmatrix reads, or a store phase writes, take 8 distinct bank groups.
 *
 *  Each unit of work takes 16 positions and 4 depth rows of one 16-element block, so it converts
 *  the 16 block scales once for 4 rows. A code byte holds slots 2k and 2k + 1, which
 *  @c nk_attention_slot_simt_ fills with positions 2t + 8h and 2t + 8h + 1 for k = 2t + h.
 *  Blocks of NaN scale decode as zeros, and the result is whether this thread met one, for
 *  @c nk_attention_value_nans_nvfp4_ampere_.
 */
NUMKONG_DEVICE int nk_attention_decode_values_nvfp4_ampere_(nk_byte_t const *codes, unsigned value_stride,
                                                            nk_byte_t const *value_scales, unsigned depth,
                                                            unsigned panel, nk_byte_t *decoded) {
    unsigned const blocks = depth / 16, position_groups = panel / 16, units = blocks * position_groups * 4;
    int nans = 0;
    for (unsigned unit = threadIdx.x; unit < units; unit += nk_attention_threads_k) {
        unsigned const quarter = unit & 3, block = (unit >> 2) % blocks, position_group = (unit >> 2) / blocks;
        unsigned const rotation = nk_attention_decoded_rows_rotation_simt_(unit);
        nk_byte_t const *scales = value_scales + position_group * 16 * blocks + block;
        nk_u32_t scale_pairs[8];
#pragma unroll 4
        for (unsigned four = 0; four != 4; ++four) {
            nk_u32_t const scale_codes = scales[four * 4 * blocks] | ((nk_u32_t)scales[(four * 4 + 1) * blocks] << 8) |
                                         ((nk_u32_t)scales[(four * 4 + 2) * blocks] << 16) |
                                         ((nk_u32_t)scales[(four * 4 + 3) * blocks] << 24);
            nk_u32_t const finite = nk_ue4m3x4_nans_to_zeros_ampere_(scale_codes);
            nans |= finite != (scale_codes & 0x7F7F7F7Fu);
            nk_ue4m3x4_to_f16x4_ampere_(finite, &scale_pairs[four * 2], &scale_pairs[four * 2 + 1]);
        }
#pragma unroll 4
        for (unsigned row = 0; row != 4; ++row) {
            unsigned const element = block * 16 + quarter * 4 + ((row + rotation) & 3);
            uint2 const packed = *(
                uint2 const *)(codes + nk_swizzled_offset_xor_line_simt_(element, position_group * 8, value_stride));
            nk_u32_t low[4], high[4];
            nk_e2m1x4_to_f16x4_ampere_(packed.x, &low[0], &low[1]);
            nk_e2m1x4_to_f16x4_ampere_(packed.x >> 16, &low[2], &low[3]);
            nk_e2m1x4_to_f16x4_ampere_(packed.y, &high[0], &high[1]);
            nk_e2m1x4_to_f16x4_ampere_(packed.y >> 16, &high[2], &high[3]);
            uint4 first, second;
            first.x = nk_f16x2_multiply_ampere_(low[0], scale_pairs[0]);
            first.y = nk_f16x2_multiply_ampere_(low[2], scale_pairs[1]);
            first.z = nk_f16x2_multiply_ampere_(high[0], scale_pairs[2]);
            first.w = nk_f16x2_multiply_ampere_(high[2], scale_pairs[3]);
            second.x = nk_f16x2_multiply_ampere_(low[1], scale_pairs[4]);
            second.y = nk_f16x2_multiply_ampere_(low[3], scale_pairs[5]);
            second.z = nk_f16x2_multiply_ampere_(high[1], scale_pairs[6]);
            second.w = nk_f16x2_multiply_ampere_(high[3], scale_pairs[7]);
            unsigned const chunk = element * (panel / 8) + position_group * 2;
            *(uint4 *)(decoded + nk_swizzled_offset_xor_line_simt_(chunk >> 3, (chunk & 7) << 4, 128)) = first;
            *(uint4 *)(decoded +
                       nk_swizzled_offset_xor_line_simt_((chunk + 1) >> 3, ((chunk + 1) & 7) << 4, 128)) = second;
        }
    }
    return nans;
}

/** @c nk_attention_fragment_values_nvfp4_blackwellrtx_ with the codes widened by table. */
NUMKONG_DEVICE void nk_attention_fragment_values_nvfp4_ampere_(nk_byte_t const *codes, unsigned code_stride,
                                                               unsigned first_byte, nk_byte_t const *scales,
                                                               unsigned scale_stride, nk_u32_t values[4]) {
    unsigned const lane = threadIdx.x & 31, group = lane >> 2, quad = lane & 3;
    nk_byte_t const *quad_scales = scales + quad * 2 * scale_stride;
    nk_u32_t low_scales, high_scales;
    nk_ue4m3x4_to_f16x4_ampere_(
        nk_ue4m3x4_nans_to_zeros_ampere_(quad_scales[0] | ((nk_u32_t)quad_scales[scale_stride] << 8) |
                                         ((nk_u32_t)quad_scales[8 * scale_stride] << 16) |
                                         ((nk_u32_t)quad_scales[9 * scale_stride] << 24)),
        &low_scales, &high_scales);
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile) {
        nk_u32_t low, high;
        nk_e2m1x4_to_f16x4_ampere_(
            *(unsigned short const *)(codes + nk_swizzled_offset_xor_line_simt_(tile * 8 + group, first_byte + quad * 2,
                                                                                code_stride)),
            &low, &high);
        values[tile * 2] = nk_f16x2_multiply_ampere_(low, low_scales);
        values[tile * 2 + 1] = nk_f16x2_multiply_ampere_(high, high_scales);
    }
}

/** Adds P · V of this warp's position groups to @p output on F16 MMAs, from the V panel that
 *  @c nk_attention_decode_values_nvfp4_ampere_ or its Blackwell RTX twin decoded. */
NUMKONG_DEVICE void nk_attention_panel_values_nvfp4_ampere_(nk_attention_frame_ampere_t const *frame, unsigned groups,
                                                            unsigned depth, unsigned max_tiles,
                                                            nk_byte_t const *decoded,
                                                            nk_u32_t const probabilities[4][4],
                                                            nk_fui32_t output[][4]) {
    unsigned const lane = threadIdx.x & 31, chunks = frame->panel / 8;
#pragma unroll nk_attention_tiles_ampere_k / 2
    for (unsigned pair = 0; pair != nk_attention_tiles_ampere_k / 2; ++pair) {
        if (pair >= max_tiles / 2 || pair * 16 >= depth) continue;
        unsigned const row = pair * 16 + (lane & 7) + (lane >> 4) * 8;
#pragma unroll nk_attention_position_groups_ampere_k
        for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
            if (position_group >= groups) continue;
            unsigned const chunk = row * chunks + frame->chunk_offset / 8 + position_group * 2 + ((lane >> 3) & 1);
            nk_u32_t values[4];
            nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(decoded + nk_swizzled_offset_xor_line_simt_(
                                                                                chunk >> 3, (chunk & 7) << 4, 128)),
                                        values);
            nk_mma_f16_ampere_(output[pair * 2], probabilities[position_group], values[0], values[1]);
            nk_mma_f16_ampere_(output[pair * 2 + 1], probabilities[position_group], values[2], values[3]);
        }
    }
}

/** Bytes of a staged NVFP4 V panel of @p panel positions: transposed codes, then their scales. */
NUMKONG_CONSTEXPR nk_size_t nk_attention_values_bytes_nvfp4_ampere_(nk_size_t depth, nk_size_t panel) {
    return depth * (panel / 2) + panel * (depth / 16);
}

/** NVFP4 depth steps of 64 elements that a narrow head keeps in registers. */
enum { nk_attention_query_steps_nvfp4_ampere_k = nk_attention_narrow_depth_ampere_k / 64 };

/** Scores this warp's rows against the chunk's position groups into @p tile_scores on F16 MMAs,
 *  taking Q from @p query_registers when @p queries_in_registers and from shared memory otherwise,
 *  scaled by the tensor scales and the softmax scale as a mantissa product and 3 powers of two. */
NUMKONG_DEVICE void nk_attention_chunk_scores_nvfp4_ampere_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, unsigned depth, int queries_in_registers,
    nk_u32_t const query_registers[nk_attention_query_steps_nvfp4_ampere_k][4],
    nk_u32_t const query_scale_registers[nk_attention_query_steps_nvfp4_ampere_k], unsigned query_row,
    nk_byte_t const *query_scales_row, nk_byte_t const *decoded_keys, nk_f32_t score_multiplier,
    nk_f32_t const score_powers[3], nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31, steps = (unsigned)nk_size_divide_round_up_(depth, 64);
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) tile_scores[tile][element].u = 0;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_nvfp4_ampere_k
        for (unsigned step = 0; step != nk_attention_query_steps_nvfp4_ampere_k; ++step)
            if (step < steps)
                nk_attention_step_scores_nvfp4_ampere_(frame, groups, depth, step, query_registers[step],
                                                       query_scale_registers[step], decoded_keys, tile_scores);
    }
    else {
        for (unsigned step = 0; step < steps; ++step) {
            nk_u32_t query[4];
            nk_load_matrices_x4_ampere_(
                nk_shared_address_ampere_(frame->queries_shared + query_row * frame->row_stride + step * 32 +
                                          (lane >> 4) * 16),
                query);
            nk_attention_step_scores_nvfp4_ampere_(
                frame, groups, depth, step, query,
                nk_attention_fragment_scales_nvfp4_ampere_(query_scales_row, query_scales_row + 8 * frame->row_stride,
                                                           depth, step),
                decoded_keys, tile_scores);
        }
    }
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            tile_scores[tile][element].f = nk_f32_scale_powers_simt_(tile_scores[tile][element].f * score_multiplier,
                                                                     score_powers);
}

/** Adds P · V of this warp's 16 positions to @p output on F16 MMAs, decoding the staged NVFP4 V
 *  panel in registers by table. */
NUMKONG_DEVICE void nk_attention_warp_values_nvfp4_ampere_(nk_attention_frame_ampere_t const *frame, unsigned depth,
                                                           unsigned max_tiles, nk_byte_t const *values,
                                                           unsigned value_stride, nk_byte_t const *value_scales,
                                                           nk_u32_t const probabilities[4], nk_fui32_t output[][4]) {
    unsigned const blocks = depth / 16;
#pragma unroll nk_attention_tiles_ampere_k / 2
    for (unsigned pair = 0; pair != nk_attention_tiles_ampere_k / 2; ++pair) {
        if (pair >= max_tiles / 2 || pair >= blocks) continue;
        nk_u32_t fragment[4];
        nk_attention_fragment_values_nvfp4_ampere_(
            values + pair * 16 * value_stride, value_stride, frame->chunk_offset / 2,
            value_scales + frame->chunk_offset * blocks + pair, blocks, fragment);
        nk_mma_f16_ampere_(output[pair * 2], probabilities, fragment[0], fragment[1]);
        nk_mma_f16_ampere_(output[pair * 2 + 1], probabilities, fragment[2], fragment[3]);
    }
}

/** Sets to NaN this warp's outputs in each V block whose UE4M3 scale is NaN at a position of the
 *  chunk from @p chunk_begin that the output's row sees, as the NVFP4 V decoders weigh such blocks
 *  as zeros. @p scales holds the chunk's block scales, @p depth / 16 bytes a position. */
NUMKONG_DEVICE void nk_attention_value_nans_nvfp4_ampere_(nk_attention_frame_ampere_t const *frame, unsigned groups,
                                                          nk_attention_work_t const *work, unsigned chunk_begin,
                                                          nk_byte_t const *scales, unsigned depth, unsigned max_tiles,
                                                          nk_fui32_t output[][4]) {
    unsigned const lane = threadIdx.x & 31, group = lane >> 2, blocks = depth / 16;
    unsigned const chunk_keys = groups * nk_attention_group_ampere_k;
#pragma unroll nk_attention_tiles_ampere_k / 2
    for (unsigned pair = 0; pair != nk_attention_tiles_ampere_k / 2; ++pair) {
        if (pair >= max_tiles / 2 || pair >= blocks) continue;
        nk_u32_t const low = __ballot_sync(0xFFFFFFFFu,
                                           lane < chunk_keys && (scales[lane * blocks + pair] & 0x7Fu) == 0x7Fu);
        nk_u32_t const high = __ballot_sync(
            0xFFFFFFFFu, lane + 32 < chunk_keys && (scales[(lane + 32) * blocks + pair] & 0x7Fu) == 0x7Fu);
        if (!(low | high)) continue;
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            unsigned const local = frame->warp_row_base + group + half * 8;
            if (local >= work->row_count) continue;
            nk_i64_t const row = nk_attention_row_position_simt_(work, local, frame->length);
            if (!((nk_diagonal_band_row_mask_simt_(frame->band, row, chunk_begin, frame->length) & low) |
                  (nk_diagonal_band_row_mask_simt_(frame->band, row, chunk_begin + 32, frame->length) & high)))
                continue;
            output[pair * 2][half * 2].u = output[pair * 2][half * 2 + 1].u = 0x7FC00000u;
            output[pair * 2 + 1][half * 2].u = output[pair * 2 + 1][half * 2 + 1].u = 0x7FC00000u;
        }
    }
}

/**
 *  @brief One NVFP4 work item on one block, on F16 MMAs over codes widened exactly by table: Q and
 *      K in registers per fragment for the scores, V decoded once per panel for P · V.
 *  @sa nk_attention_block_bf16_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_block_nvfp4_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                     nk_attention_split_t split,
                                                     nk_attention_arguments_t const *arguments,
                                                     nk_attention_work_t const *work, nk_byte_t *shared) {

    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 31;
    nk_attention_frame_ampere_t const frame = nk_attention_frame_ampere_(
        width, mask, split, 1, (unsigned)nk_attention_row_bytes_simt_(nk_nvfp4_k, arguments->depth), arguments, work,
        shared);
    unsigned const depth = (unsigned)arguments->depth, blocks = depth / 16;
    unsigned const steps = (unsigned)nk_size_divide_round_up_(depth, 64);
    unsigned const groups = split == nk_attention_split_positions_k ? 1 : frame.panel / nk_attention_group_ampere_k;
    unsigned const max_tiles = width == nk_attention_width_128_k ? nk_attention_narrow_depth_ampere_k / 8
                                                                 : nk_attention_tiles_ampere_k;
    // V rows hold half a byte per position, and the panel's V scales follow them; the positions
    // split decodes V in registers from two such panels in turn, the rows split K then V into one
    // F16 panel that every warp reads.
    int const positions = split == nk_attention_split_positions_k;
    unsigned const value_stride = frame.panel / 2;
    unsigned const values_bytes = (unsigned)nk_attention_values_bytes_nvfp4_ampere_(depth, frame.panel);
    nk_byte_t const *value_scales_plane = frame.values_plane + depth * (frame.positions_padded / 2);
    nk_byte_t *decoded = shared + nk_dynamic_shared_bytes_ampere_() -
                         frame.panel * nk_attention_decoded_stride_nvfp4_ampere_(depth);
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)arguments->packed;
    nk_i32_t query_exponent, key_exponent;
    nk_f32_t const query_mantissa = nk_f32_split_simt_(
        arguments->query_tensor_scale ? *arguments->query_tensor_scale : 1.0f, &query_exponent);
    nk_f32_t const score_multiplier = arguments->scale2 * query_mantissa *
                                      nk_f32_split_simt_(header->key_tensor_scale, &key_exponent);
    nk_f32_t score_powers[3];
    nk_f32_split_powers_simt_(query_exponent + key_exponent, score_powers);
    // Retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    if (frame.panel_first < frame.panel_end)
        nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, (nk_size_t)frame.panel_first * frame.panel,
                                        frame.panel, frame.row_bytes);
    nk_commit_async_ampere_();

    nk_attention_stage_queries_nvfp4_ampere_(arguments, work, frame.queries_shared, frame.block_rows, frame.row_stride,
                                             frame.row_bytes);
    __syncthreads();

    nk_u32_t query_registers[nk_attention_query_steps_nvfp4_ampere_k][4];
    nk_u32_t query_scale_registers[nk_attention_query_steps_nvfp4_ampere_k];
    unsigned const query_row = frame.warp_row_base + (lane & 7) + ((lane >> 3) & 1) * 8;
    nk_byte_t const *query_scales_row = frame.queries_shared + (frame.warp_row_base + (lane >> 2)) * frame.row_stride;
    int const queries_in_registers = width == nk_attention_width_128_k;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_nvfp4_ampere_k
        for (unsigned step = 0; step != nk_attention_query_steps_nvfp4_ampere_k; ++step)
            if (step < steps) {
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame.queries_shared + query_row * frame.row_stride + step * 32 +
                                              (lane >> 4) * 16),
                    query_registers[step]);
                query_scale_registers[step] = nk_attention_fragment_scales_nvfp4_ampere_(
                    query_scales_row, query_scales_row + 8 * frame.row_stride, depth, step);
            }
    }
    // Every warp holds its Q, so V may refill the buffer a narrow head stages Q in.
    __syncthreads();
    if (frame.panel_first < frame.panel_end) {
        nk_size_t const panel_position = (nk_size_t)frame.panel_first * frame.panel;
        nk_attention_stage_columns_ampere_(frame.values_shared, frame.values_plane, frame.positions_padded / 2,
                                           panel_position / 2, frame.panel / 2, depth);
        nk_attention_stage_rows_ampere_(frame.values_shared + depth * value_stride,
                                        value_scales_plane + panel_position * blocks, 0, 1, frame.panel * blocks);
    }
    nk_commit_async_ampere_();

    nk_f32_t row_max[2] = {negative_infinity, negative_infinity}, row_sum[2] = {0, 0};
    nk_fui32_t output[nk_attention_tiles_ampere_k][4];
#pragma unroll nk_attention_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_tiles_ampere_k; ++tile) {
        if (tile >= max_tiles) continue;
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) output[tile][element].u = 0;
    }

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_byte_t *values = frame.values_shared +
                            (positions && ((panel_index - frame.panel_first) & 1) ? values_bytes : 0);
        nk_byte_t *value_scales = values + depth * value_stride;
        nk_wait_async_ampere_(0);
        // K and V have landed, and every warp is done with the panel buffers this refills.
        __syncthreads();
        nk_size_t const panel_position = (nk_size_t)panel_index * frame.panel;
        nk_size_t const next_position = panel_position + frame.panel;
        if (!positions) {
            nk_attention_decode_keys_nvfp4_ampere_(&frame, depth, decoded);
            // Every warp sees the widened K, and none reads the K codes this refills.
            __syncthreads();
            if (panel_index + 1 < frame.panel_end)
                nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, next_position, frame.panel,
                                                frame.row_bytes);
            nk_commit_async_ampere_();
        }
        else if (panel_index + 1 < frame.panel_end) {
            nk_byte_t *next_values = values == frame.values_shared ? values + values_bytes : frame.values_shared;
            nk_attention_stage_columns_ampere_(next_values, frame.values_plane, frame.positions_padded / 2,
                                               next_position / 2, frame.panel / 2, depth);
            nk_attention_stage_rows_ampere_(next_values + depth * value_stride,
                                            value_scales_plane + next_position * blocks, 0, 1, frame.panel * blocks);
            nk_commit_async_ampere_();
        }

        unsigned const chunk_begin = (unsigned)panel_position + frame.chunk_offset;
        nk_diagonal_band_coverage_t const coverage = nk_attention_tile_coverage_simt_(
            frame.band, frame.warp_first, frame.warp_rows, chunk_begin, groups * nk_attention_group_ampere_k,
            frame.length);
        int const active = coverage != nk_diagonal_band_outside_k;
        nk_u32_t probabilities[4][4];
        if (active) {
            nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4];
            nk_attention_chunk_scores_nvfp4_ampere_(
                &frame, groups, depth, queries_in_registers, query_registers, query_scale_registers, query_row,
                query_scales_row, positions ? NUMKONG_NULL : decoded, score_multiplier, score_powers, tile_scores);
            nk_f32_t correction[2] = {1.0f, 1.0f};
            nk_attention_softmax_ampere_(nk_cross_epilogue_f32_k, tile_scores, &frame, groups, work, 1.0f, coverage,
                                         chunk_begin, row_max, row_sum, correction);
            nk_attention_pack_weights_f16_ampere_(tile_scores, groups, row_sum, probabilities);
            nk_attention_rescale_ampere_(output, max_tiles, frame.depth_tiles, correction);
        }

        // Every warp is done with the widened K, or with the K codes this refills.
        __syncthreads();
        int value_nans = positions;
        if (!positions) {
            value_nans = nk_attention_decode_values_nvfp4_ampere_(values, value_stride, value_scales, depth,
                                                                  frame.panel, decoded);
            // Every warp sees the widened V, and none reads the V codes this refills.
            value_nans = __syncthreads_or(value_nans);
            if (panel_index + 1 < frame.panel_end) {
                nk_attention_stage_columns_ampere_(values, frame.values_plane, frame.positions_padded / 2,
                                                   next_position / 2, frame.panel / 2, depth);
                nk_attention_stage_rows_ampere_(value_scales, value_scales_plane + next_position * blocks, 0, 1,
                                                frame.panel * blocks);
            }
        }
        else if (panel_index + 1 < frame.panel_end)
            nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, next_position, frame.panel,
                                            frame.row_bytes);
        nk_commit_async_ampere_();
        if (!active) continue;
        if (positions)
            nk_attention_warp_values_nvfp4_ampere_(&frame, depth, max_tiles, values, value_stride, value_scales,
                                                   probabilities[0], output);
        else nk_attention_panel_values_nvfp4_ampere_(&frame, groups, depth, max_tiles, decoded, probabilities, output);
        // The rows split restages its V scales by now, so it reads the plane's
        if (value_nans)
            nk_attention_value_nans_nvfp4_ampere_(
                &frame, groups, work, chunk_begin,
                positions ? value_scales + frame.chunk_offset * blocks : value_scales_plane + panel_position * blocks,
                depth, max_tiles, output);
    }

    nk_attention_finish_ampere_(split, &frame, max_tiles, output, row_max, row_sum,
                                nk_attention_weight_unit_f16_ampere_(), header->value_tensor_scale, shared, arguments,
                                work);
}

/** Dynamic shared memory of a launch, the panel buffers of every work item a block walks. */
NUMKONG_DEVICE unsigned char *nk_attention_dynamic_shared_ampere_(void) {
    extern __shared__ __align__(128) unsigned char nk_attention_shared_ampere_[];
    return nk_attention_shared_ampere_;
}

/**
 *  @brief Every @c bf16 work item of a launch, walked with a stride of the grid, each on the split
 *      the row count of its block calls for.
 *  @sa nk_attention_block_bf16_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_bf16_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                   nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        // The whole block's rows pick the split, so a window that cuts the block splits it alike.
        nk_size_t const block_first = work.row_first / nk_attention_block_rows_k * nk_attention_block_rows_k;
        if (work.query_count * work.heads_selected - block_first <= nk_attention_warp_rows_ampere_k)
            nk_attention_block_bf16_ampere_(width, mask, nk_attention_split_positions_k, arguments, &work,
                                            nk_attention_dynamic_shared_ampere_());
        else
            nk_attention_block_bf16_ampere_(width, mask, nk_attention_split_rows_k, arguments, &work,
                                            nk_attention_dynamic_shared_ampere_());
    }
}

/**
 *  @brief Every @c f16 work item of a launch, walked with a stride of the grid, each on the split
 *      the row count of its block calls for.
 *  @sa nk_attention_block_f16_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_f16_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                  nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        // The whole block's rows pick the split, so a window that cuts the block splits it alike.
        nk_size_t const block_first = work.row_first / nk_attention_block_rows_k * nk_attention_block_rows_k;
        if (work.query_count * work.heads_selected - block_first <= nk_attention_warp_rows_ampere_k)
            nk_attention_block_f16_ampere_(width, mask, nk_attention_split_positions_k, arguments, &work,
                                           nk_attention_dynamic_shared_ampere_());
        else
            nk_attention_block_f16_ampere_(width, mask, nk_attention_split_rows_k, arguments, &work,
                                           nk_attention_dynamic_shared_ampere_());
    }
}

/**
 *  @brief Every @c e4m3 work item of a launch, walked with a stride of the grid, each on the split
 *      the row count of its block calls for.
 *  @sa nk_attention_block_e4m3_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_e4m3_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                   nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        // The whole block's rows pick the split, so a window that cuts the block splits it alike.
        nk_size_t const block_first = work.row_first / nk_attention_block_rows_k * nk_attention_block_rows_k;
        if (work.query_count * work.heads_selected - block_first <= nk_attention_warp_rows_ampere_k)
            nk_attention_block_e4m3_ampere_(width, mask, nk_attention_split_positions_k, arguments, &work,
                                            nk_attention_dynamic_shared_ampere_());
        else
            nk_attention_block_e4m3_ampere_(width, mask, nk_attention_split_rows_k, arguments, &work,
                                            nk_attention_dynamic_shared_ampere_());
    }
}

/**
 *  @brief Every @c i8 work item of a launch, walked with a stride of the grid, each on the split
 *      the row count of its block calls for.
 *  @sa nk_attention_block_i8_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_i8_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                 nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        // The whole block's rows pick the split, so a window that cuts the block splits it alike.
        nk_size_t const block_first = work.row_first / nk_attention_block_rows_k * nk_attention_block_rows_k;
        if (work.query_count * work.heads_selected - block_first <= nk_attention_warp_rows_ampere_k)
            nk_attention_block_i8_ampere_(width, mask, nk_attention_split_positions_k, arguments, &work,
                                          nk_attention_dynamic_shared_ampere_());
        else
            nk_attention_block_i8_ampere_(width, mask, nk_attention_split_rows_k, arguments, &work,
                                          nk_attention_dynamic_shared_ampere_());
    }
}

/**
 *  @brief Every NVFP4 work item of a launch, walked with a stride of the grid, each on the split
 *      the row count of its block calls for.
 *  @sa nk_attention_block_nvfp4_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_nvfp4_ampere_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                    nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_cuda_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_cuda_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x) {
        // The whole block's rows pick the split, so a window that cuts the block splits it alike.
        nk_size_t const block_first = work.row_first / nk_attention_block_rows_k * nk_attention_block_rows_k;
        if (work.query_count * work.heads_selected - block_first <= nk_attention_warp_rows_ampere_k)
            nk_attention_block_nvfp4_ampere_(width, mask, nk_attention_split_positions_k, arguments, &work,
                                             nk_attention_dynamic_shared_ampere_());
        else
            nk_attention_block_nvfp4_ampere_(width, mask, nk_attention_split_rows_k, arguments, &work,
                                             nk_attention_dynamic_shared_ampere_());
    }
}

#pragma endregion Tile

#pragma region Backward

enum {
    // Deepest BF16 head the backward runs on tensor cores; deeper ones take the @c cuda kernels.
    nk_attention_backward_depth_ampere_k = 256,
    // Gradient columns a warp accumulates in registers at once; deeper heads take slices of them,
    // recomputing S and dP for each.
    nk_attention_backward_slice_ampere_k = 128,
    nk_attention_backward_tiles_ampere_k = nk_attention_backward_slice_ampere_k / 8,
};

/** Per-row state of the folded rows a backward block holds, at most 128. */
typedef struct {
    nk_f32_t log_sum_exp2[128];

    /** D = dO · O, the softmax gradient's row offset. */
    nk_f32_t dot[128];
    unsigned key_begin[128];
    unsigned key_end[128];
} nk_attention_backward_rows_ampere_t;

/** Shared memory of a backward block: 64-row panels of K, V, Q and dO, then the rows' state. */
NUMKONG_INLINE nk_size_t nk_attention_backward_shared_ampere_(nk_size_t depth) {
    nk_size_t const row_stride = nk_size_round_up_to_multiple_(depth * sizeof(nk_bf16_t), nk_attention_step_bytes_k) +
                                 nk_attention_row_padding_ampere_k;
    return 4 * nk_attention_panel_k * row_stride + sizeof(nk_attention_backward_rows_ampere_t);
}

/** Rounds @p low and @p high to a BF16 pair, finite values past BF16's largest clamped to it with
 *  their sign, so a finite value never rounds to an infinity; NaN and infinities pass unchanged. */
NUMKONG_DEVICE nk_u32_t nk_attention_backward_narrow_bf16x2_ampere_(nk_f32_t low, nk_f32_t high) {
    nk_fui16_t largest_bf16;
    largest_bf16.bf = NUMKONG_BF16_MAX;
    nk_f32_t const largest = __uint_as_float((nk_u32_t)largest_bf16.u << 16);
    low = isfinite(low) && fabsf(low) > largest ? copysignf(largest, low) : low;
    high = isfinite(high) && fabsf(high) > largest ? copysignf(largest, high) : high;
    return nk_f32x2_to_bf16x2_ampere_(low, high);
}

/** Packs the four channels from @p element_first of a row as BF16 pairs of Q and of dO, the latter
 *  through the narrowing clamp, zero past @p depth or unless @p live, and returns @p dot plus their
 *  share of D = dO · O. D sums the rounded dO that dP sees, so its rounding cancels in dP − D. */
NUMKONG_DEVICE nk_f32_t nk_attention_backward_load_quad_ampere_(nk_u16_t const *query_row, nk_f32_t const *gradient_row,
                                                                nk_f32_t const *output_row, int live,
                                                                nk_size_t element_first, nk_size_t depth,
                                                                nk_u32_t query_words[2], nk_u32_t gradient_words[2],
                                                                nk_f32_t dot) {
    nk_u32_t queries[4];
    nk_f32_t gradients[4], outputs[4];
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index) {
        nk_size_t const element = element_first + index;
        int const inside = live && element < depth;
        queries[index] = inside ? query_row[element] : 0u;
        gradients[index] = inside ? gradient_row[element] : 0.0f;
        outputs[index] = inside ? output_row[element] : 0.0f;
    }
    query_words[0] = queries[0] | queries[1] << 16, query_words[1] = queries[2] | queries[3] << 16;
    gradient_words[0] = nk_attention_backward_narrow_bf16x2_ampere_(gradients[0], gradients[1]);
    gradient_words[1] = nk_attention_backward_narrow_bf16x2_ampere_(gradients[2], gradients[3]);
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index)
        dot = fmaf(
            __uint_as_float(index & 1 ? gradient_words[index / 2] & 0xFFFF0000u : gradient_words[index / 2] << 16),
            outputs[index], dot);
    return dot;
}

/**
 *  @brief Stages @p rows folded rows of @p task from @p first, its query heads interleaved per
 *      query: Q and dO as BF16 in @p chunks 16-byte chunks per row, zero past the head, and each
 *      row's state, the rows past the task seeing no keys.
 *  @param[in] block_bytes Bytes of a 128-byte column block of the 128-byte swizzle the chunks land
 *      in, or 0 for plain rows @p row_stride bytes apart.
 *  @param[in] warp This warp's index among the @p warps that stage.
 */
NUMKONG_DEVICE void nk_attention_backward_stage_rows_ampere_(
    nk_attention_backward_arguments_t const *arguments, nk_attention_backward_task_t const *task, nk_size_t first,
    unsigned rows, unsigned chunks, unsigned block_bytes, unsigned row_stride, unsigned char *queries_shared,
    unsigned char *gradients_shared, nk_attention_backward_rows_ampere_t *state, unsigned warp, unsigned warps) {
    // Each warp keeps four rows' loads in flight, a lane taking four adjacent elements of each row.
    enum { rows_in_flight_k = 4 };
    unsigned const lane = threadIdx.x & 31;
    nk_size_t const depth = arguments->depth, group = arguments->head_count / arguments->key_value_head_count;
    for (unsigned base = warp * rows_in_flight_k; base < rows; base += warps * rows_in_flight_k) {
        nk_size_t queries[rows_in_flight_k], tokens[rows_in_flight_k], heads[rows_in_flight_k];
        nk_u16_t const *query_rows[rows_in_flight_k];
        nk_f32_t const *output_rows[rows_in_flight_k], *gradient_rows[rows_in_flight_k];
        nk_f32_t dots[rows_in_flight_k];
        int lives[rows_in_flight_k];
#pragma unroll rows_in_flight_k
        for (unsigned row = 0; row != rows_in_flight_k; ++row) {
            nk_size_t const folded = first + base + row;
            queries[row] = folded / group, lives[row] = base + row < rows && queries[row] < task->rows;
            tokens[row] = arguments->query_offsets[task->segment] + queries[row];
            heads[row] = task->key_value_head * group + folded % group;
            query_rows[row] = (nk_u16_t const *)(arguments->queries + tokens[row] * arguments->query_stride) +
                              heads[row] * depth;
            nk_size_t const offset = tokens[row] * arguments->output_stride;
            output_rows[row] = (nk_f32_t const *)nk_advance_bytes_const_(arguments->output, offset) +
                               heads[row] * depth;
            gradient_rows[row] = (nk_f32_t const *)nk_advance_bytes_const_(arguments->output_gradient, offset) +
                                 heads[row] * depth;
            dots[row] = 0;
        }
        for (unsigned step = 0; step < chunks * 8; step += 128) {
            unsigned const element_first = step + lane * 4;
            nk_u32_t query_words[rows_in_flight_k][2], gradient_words[rows_in_flight_k][2];
#pragma unroll rows_in_flight_k
            for (unsigned row = 0; row != rows_in_flight_k; ++row)
                dots[row] = nk_attention_backward_load_quad_ampere_(query_rows[row], gradient_rows[row],
                                                                    output_rows[row], lives[row], element_first, depth,
                                                                    query_words[row], gradient_words[row], dots[row]);
            if (element_first >= chunks * 8) continue;
#pragma unroll rows_in_flight_k
            for (unsigned row = 0; row != rows_in_flight_k; ++row) {
                if (base + row >= rows) continue;
                unsigned const local = base + row, byte = element_first * 2;
                unsigned const destination = block_bytes ? nk_swizzled_offset_xor_line_panels_simt_(local, byte, 128,
                                                                                                    block_bytes)
                                                         : local * row_stride + byte;
                *(uint2 *)(queries_shared + destination) = make_uint2(query_words[row][0], query_words[row][1]);
                *(uint2 *)(gradients_shared + destination) = make_uint2(gradient_words[row][0], gradient_words[row][1]);
            }
        }
#pragma unroll rows_in_flight_k
        for (unsigned row = 0; row != rows_in_flight_k; ++row)
            for (unsigned offset = 16; offset != 0; offset >>= 1)
                dots[row] += __shfl_xor_sync(0xFFFFFFFFu, dots[row], offset);
        if (lane != 0) continue;
#pragma unroll rows_in_flight_k
        for (unsigned row = 0; row != rows_in_flight_k; ++row) {
            if (base + row >= rows) continue;
            unsigned const local = base + row;
            nk_size_t key_begin = 0, key_end = 0;
            if (lives[row])
                nk_diagonal_band_row_range_simt_(arguments->band, task->first_band_row + (nk_i64_t)queries[row],
                                                 task->length, &key_begin, &key_end);
            state->log_sum_exp2[local] =
                lives[row]
                    ? arguments->log_sum_exp[tokens[row] * arguments->head_count + heads[row]] * NUMKONG_F32_LOG2E_
                    : 0.0f;
            state->dot[local] = dots[row];
            state->key_begin[local] = (unsigned)key_begin, state->key_end[local] = (unsigned)key_end;
        }
    }
}

/** Writes each folded row's dO as BF16 over the start of its dQ row and D = dO · O over that row's
 *  last float, a warp per row, so both passes copy them as they copy Q. */
NUMKONG_DEVICE void nk_attention_backward_prepare_ampere_(nk_attention_backward_arguments_t const *arguments) {
    unsigned const lane = threadIdx.x & 31;
    nk_size_t const depth = arguments->depth, group = arguments->head_count / arguments->key_value_head_count;
    nk_size_t const warp = (blockIdx.x * (nk_size_t)blockDim.x + threadIdx.x) >> 5;
    nk_size_t const warps = (gridDim.x * (nk_size_t)blockDim.x) >> 5;
    nk_size_t segment_first = arguments->tasks_begin / arguments->key_value_head_count, items_before = 0, task, folded;
    for (nk_size_t item = warp;
         nk_attention_backward_next_cuda_(arguments, 0, 1, &segment_first, &items_before, item, &task, &folded);
         item += warps) {
        nk_size_t const segment = task / arguments->key_value_head_count;
        nk_size_t const key_value_head = task % arguments->key_value_head_count;
        nk_size_t const token = arguments->query_offsets[segment] + folded / group;
        nk_size_t const head = key_value_head * group + folded % group, offset = token * arguments->output_stride;
        nk_f32_t const *output_row = (nk_f32_t const *)nk_advance_bytes_const_(arguments->output, offset) +
                                     head * depth;
        nk_f32_t const *gradient_row = (nk_f32_t const *)nk_advance_bytes_const_(arguments->output_gradient, offset) +
                                       head * depth;
        nk_f32_t *prepared_row = (nk_f32_t *)nk_advance_bytes_(arguments->query_gradient,
                                                               token * arguments->query_gradient_stride) +
                                 head * depth;
        nk_f32_t dot = 0;
        nk_u32_t *prepared_pairs = (nk_u32_t *)prepared_row;
        // Four adjacent elements per lane per 128, as the staging of unprepared rows sums them.
        for (nk_size_t element = lane * 4; element < depth; element += 128) {
            nk_u32_t const pairs[2] = {
                nk_attention_backward_narrow_bf16x2_ampere_(gradient_row[element], gradient_row[element + 1]),
                nk_attention_backward_narrow_bf16x2_ampere_(gradient_row[element + 2], gradient_row[element + 3])};
            // D sums the rounded dO that dP sees, so its rounding cancels in dP − D.
#pragma unroll 4
            for (unsigned index = 0; index != 4; ++index)
                dot = fmaf(__uint_as_float(index & 1 ? pairs[index / 2] & 0xFFFF0000u : pairs[index / 2] << 16),
                           output_row[element + index], dot);
            prepared_pairs[element / 2] = pairs[0], prepared_pairs[element / 2 + 1] = pairs[1];
        }
        for (unsigned offset = 16; offset != 0; offset >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
        if (lane == 0) prepared_row[depth - 1] = dot;
    }
}

/**
 *  @brief Issues, from @p thread of @p threads, the asynchronous copies of @p rows folded rows of
 *      @p task from the one @p remainder heads into @p query_first: Q from the queries and dO from
 *      the prepared dQ rows unless @p copies is zero. Rows take @p chunks 16-byte chunks, zero past
 *      the head and the task, and each row's state lands in @p state.
 *  @param[in] block_bytes Bytes of a 128-byte column block of the 128-byte swizzle the chunks land
 *      in, or 0 for plain rows @p row_stride bytes apart.
 */
NUMKONG_DEVICE void nk_attention_backward_copy_rows_ampere_(nk_attention_backward_arguments_t const *arguments,
                                                            nk_attention_backward_task_t const *task,
                                                            nk_size_t query_first, unsigned remainder, unsigned rows,
                                                            unsigned chunks, unsigned block_bytes, unsigned row_stride,
                                                            nk_byte_t *queries_shared, nk_byte_t *gradients_shared,
                                                            nk_attention_backward_rows_ampere_t *state, int copies,
                                                            unsigned thread, unsigned threads) {
    nk_size_t const depth = arguments->depth;
    unsigned const group = (unsigned)(arguments->head_count / arguments->key_value_head_count);
    nk_size_t const segment_first = arguments->query_offsets[task->segment];
    unsigned const row_chunks = (unsigned)(depth * 2 / 16);
    // A thread keeps one chunk column across rows, and rows divide by the group in 32 bits.
    unsigned const row_step = threads / chunks, chunk = thread % chunks;
    for (unsigned local = thread / chunks; copies && local < rows && thread < row_step * chunks; local += row_step) {
        unsigned const offset = remainder + local;
        nk_size_t const query = query_first + offset / group;
        nk_size_t const token = segment_first + query, head = task->key_value_head * group + offset % group;
        int const inside = query < task->rows && chunk < row_chunks;
        nk_byte_t const *query_row = arguments->queries + token * arguments->query_stride + head * depth * 2;
        nk_byte_t const *gradient_row = (nk_byte_t const *)arguments->query_gradient +
                                        token * arguments->query_gradient_stride + head * depth * 4;
        unsigned const destination = block_bytes
                                         ? nk_swizzled_offset_xor_line_panels_simt_(local, chunk * 16, 128, block_bytes)
                                         : local * row_stride + chunk * 16;
        nk_copy_b128_async_ampere_(nk_shared_address_ampere_(queries_shared + destination),
                                   inside ? query_row + chunk * 16 : arguments->queries, inside ? 16 : 0);
        nk_copy_b128_async_ampere_(nk_shared_address_ampere_(gradients_shared + destination),
                                   inside ? gradient_row + chunk * 16 : arguments->queries, inside ? 16 : 0);
    }
    for (unsigned local = thread; local < rows; local += threads) {
        unsigned const offset = remainder + local;
        nk_size_t const query = query_first + offset / group;
        nk_size_t const token = segment_first + query, head = task->key_value_head * group + offset % group;
        int const live = query < task->rows;
        nk_f32_t const *prepared_row = (nk_f32_t const *)nk_advance_bytes_const_(
                                           arguments->query_gradient, token * arguments->query_gradient_stride) +
                                       head * depth;
        nk_size_t key_begin = 0, key_end = 0;
        if (live)
            nk_diagonal_band_row_range_simt_(arguments->band, task->first_band_row + (nk_i64_t)query, task->length,
                                             &key_begin, &key_end);
        state->log_sum_exp2[local] =
            live ? arguments->log_sum_exp[token * arguments->head_count + head] * NUMKONG_F32_LOG2E_ : 0.0f;
        state->dot[local] = live ? prepared_row[depth - 1] : 0.0f;
        state->key_begin[local] = (unsigned)key_begin, state->key_end[local] = (unsigned)key_end;
    }
}

/** Brings @p rows folded rows of @p task from @p first, the one @p remainder heads into
 *  @p query_first, into shared memory from @p thread of @p threads: the prepared rows' copies, as
 *  @c nk_attention_backward_copy_rows_ampere_ issues them, where the launch prepared them, and
 *  otherwise rows @c nk_attention_backward_stage_rows_ampere_ stages from the outputs. */
NUMKONG_DEVICE void nk_attention_backward_fill_rows_ampere_(nk_attention_backward_arguments_t const *arguments,
                                                            nk_attention_backward_task_t const *task, nk_size_t first,
                                                            nk_size_t query_first, unsigned remainder, unsigned rows,
                                                            unsigned chunks, unsigned block_bytes, unsigned row_stride,
                                                            nk_byte_t *queries_shared, nk_byte_t *gradients_shared,
                                                            nk_attention_backward_rows_ampere_t *state, int copies,
                                                            unsigned thread, unsigned threads) {
    if (arguments->prepared)
        nk_attention_backward_copy_rows_ampere_(arguments, task, query_first, remainder, rows, chunks, block_bytes,
                                                row_stride, queries_shared, gradients_shared, state, copies, thread,
                                                threads);
    else
        nk_attention_backward_stage_rows_ampere_(arguments, task, first, rows, chunks, block_bytes, row_stride,
                                                 queries_shared, gradients_shared, state, thread >> 5, threads >> 5);
}

/** The keys the folded rows from @p first to @p last see together. */
NUMKONG_DEVICE void nk_attention_backward_span_ampere_(nk_attention_backward_arguments_t const *arguments,
                                                       nk_attention_backward_task_t const *task, nk_size_t first,
                                                       nk_size_t last, nk_size_t *key_begin, nk_size_t *key_end) {
    nk_size_t const group = arguments->head_count / arguments->key_value_head_count;
    nk_attention_rows_keys_simt_(arguments->band, task->first_band_row + (nk_i64_t)(first / group),
                                 task->first_band_row + (nk_i64_t)(last / group), task->length, key_begin, key_end);
}

/** P = 2^(S · scale₂ − lse₂) and dS = P · (dP − D) of one 16 × 16 fragment pair, @p transposed when
 *  rows run along the fragments' columns, packed into BF16 A fragments; positions a row does not
 *  see weigh 0 and score 0. Returns whether such a position met a non-finite S or dP, which the
 *  products would turn into NaN through its zero, or a seen one got a non-finite dS. */
NUMKONG_DEVICE int nk_attention_backward_weights_ampere_(nk_fui32_t const scores[2][4],
                                                         nk_fui32_t const weight_gradients[2][4],
                                                         nk_attention_backward_rows_ampere_t const *rows,
                                                         unsigned row_first, unsigned position_first, int transposed,
                                                         nk_f32_t scale2, nk_u32_t weights[4],
                                                         nk_u32_t score_gradients[4]) {
    unsigned const lane = threadIdx.x & 31, fragment_row = lane >> 2, quad = lane & 3;
    nk_f32_t weight[2][4], score_gradient[2][4];
    int unseen_non_finite = 0;
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            unsigned const across = fragment_row + (element >> 1) * 8, along = tile * 8 + quad * 2 + (element & 1);
            unsigned const local = row_first + (transposed ? along : across);
            unsigned const position = position_first + (transposed ? across : along);
            int const visible = position >= rows->key_begin[local] && position < rows->key_end[local];
            nk_f32_t const score = scores[tile][element].f, weight_gradient = weight_gradients[tile][element].f;
            weight[tile][element] = visible ? nk_f32_exp2_cuda_(score * scale2 - rows->log_sum_exp2[local]) : 0.0f;
            score_gradient[tile][element] = visible ? weight[tile][element] * (weight_gradient - rows->dot[local])
                                                    : 0.0f;
            unseen_non_finite |= !visible & !(isfinite(score) & isfinite(weight_gradient));
            // dP and D of finite operands can each overflow F32; the redo rebuilds dS
            unseen_non_finite |= visible & !isfinite(score_gradient[tile][element]);
        }
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 2
        for (unsigned half = 0; half != 2; ++half) {
            weights[tile * 2 + half] = nk_attention_backward_narrow_bf16x2_ampere_(weight[tile][half * 2],
                                                                                   weight[tile][half * 2 + 1]);
            score_gradients[tile * 2 + half] = nk_attention_backward_narrow_bf16x2_ampere_(
                score_gradient[tile][half * 2], score_gradient[tile][half * 2 + 1]);
        }
    return unseen_non_finite;
}

/** Zeroes a slice's gradient tiles. */
NUMKONG_DEVICE void nk_attention_backward_clear_ampere_(nk_fui32_t gradient[nk_attention_backward_tiles_ampere_k][4]) {
#pragma unroll nk_attention_backward_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_backward_tiles_ampere_k; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) gradient[tile][element].u = 0;
}

/** Writes one @p half of a slice's key gradient tiles, times @p scale, and its value gradient
 *  tiles as they are, into the rows at @p key_row and @p value_row. */
NUMKONG_DEVICE void nk_attention_backward_store_keys_ampere_(
    nk_f32_t *key_row, nk_f32_t *value_row, nk_fui32_t const key_gradient[nk_attention_backward_tiles_ampere_k][4],
    nk_fui32_t const value_gradient[nk_attention_backward_tiles_ampere_k][4], unsigned half, unsigned pair_first,
    nk_size_t depth, nk_f32_t scale) {
    unsigned const quad = threadIdx.x & 3;
#pragma unroll nk_attention_backward_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_backward_tiles_ampere_k; ++tile)
#pragma unroll 2
        for (unsigned element = 0; element != 2; ++element) {
            unsigned const column = (pair_first * 2 + tile) * 8 + quad * 2 + element;
            if (column >= depth) continue;
            key_row[column] = key_gradient[tile][half * 2 + element].f * scale;
            value_row[column] = value_gradient[tile][half * 2 + element].f;
        }
}

/** Writes one @p half of a slice's query gradient tiles, times @p scale, into the row at
 *  @p destination. */
NUMKONG_DEVICE void nk_attention_backward_store_queries_ampere_(
    nk_f32_t *destination, nk_fui32_t const query_gradient[nk_attention_backward_tiles_ampere_k][4], unsigned half,
    unsigned pair_first, nk_size_t depth, nk_f32_t scale) {
    unsigned const quad = threadIdx.x & 3;
#pragma unroll nk_attention_backward_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_backward_tiles_ampere_k; ++tile)
#pragma unroll 2
        for (unsigned element = 0; element != 2; ++element) {
            unsigned const column = (pair_first * 2 + tile) * 8 + quad * 2 + element;
            if (column < depth) destination[column] = query_gradient[tile][half * 2 + element].f * scale;
        }
}

/** Adds the staged folded rows from @p first, 16 at a time up to @p folded_rows, to this warp's 16
 *  keys' gradients in the slice from pair @p pair_first: Sᵀ = K · Qᵀ and dPᵀ = V · dOᵀ over the
 *  full depth, keys on fragment rows, then dV += Pᵀ · dO and dK += dSᵀ · Q. Returns whether an
 *  unseen pair met a non-finite operand, as @c nk_attention_backward_weights_ampere_ says. */
NUMKONG_DEVICE int nk_attention_backward_add_key_rows_ampere_(
    nk_attention_backward_arguments_t const *arguments, nk_byte_t const *keys_shared, nk_byte_t const *values_shared,
    nk_byte_t const *queries_shared, nk_byte_t const *gradients_shared, nk_attention_backward_rows_ampere_t const *rows,
    unsigned row_stride, unsigned depth_steps, unsigned depth_tiles, unsigned key_first, nk_size_t first,
    nk_size_t folded_rows, unsigned pair_first, nk_fui32_t key_gradient[nk_attention_backward_tiles_ampere_k][4],
    nk_fui32_t value_gradient[nk_attention_backward_tiles_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // `ldmatrix.x4` lanes: an A fragment or a transposed B pair, then a B pair.
    unsigned const a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_column = (lane >> 4) * 16;
    unsigned const b_row = (lane & 7) + (lane >> 4) * 8, b_column = ((lane >> 3) & 1) * 16;
    int unseen_non_finite = 0;
    for (unsigned row_group = 0; row_group < nk_attention_panel_k / 16; ++row_group) {
        if (first + row_group * 16 >= folded_rows) break;
        nk_fui32_t scores[2][4], weight_gradients[2][4];
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                scores[tile][element].u = 0, weight_gradients[tile][element].u = 0;
        for (unsigned step = 0; step < depth_steps; ++step) {
            unsigned const a_offset = (warp * 16 + a_row) * row_stride + step * 32 + a_column;
            unsigned const b_offset = (row_group * 16 + b_row) * row_stride + step * 32 + b_column;
            nk_u32_t keys[4], values[4], queries[4], gradients[4];
            nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(keys_shared + a_offset), keys);
            nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(values_shared + a_offset), values);
            nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(queries_shared + b_offset), queries);
            nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(gradients_shared + b_offset), gradients);
            nk_mma_bf16_ampere_(scores[0], keys, queries[0], queries[1]);
            nk_mma_bf16_ampere_(scores[1], keys, queries[2], queries[3]);
            nk_mma_bf16_ampere_(weight_gradients[0], values, gradients[0], gradients[1]);
            nk_mma_bf16_ampere_(weight_gradients[1], values, gradients[2], gradients[3]);
        }
        nk_u32_t weights[4], score_gradients[4];
        unseen_non_finite |= nk_attention_backward_weights_ampere_(scores, weight_gradients, rows, row_group * 16,
                                                                   key_first + warp * 16, 1, arguments->scale2, weights,
                                                                   score_gradients);
#pragma unroll nk_attention_backward_tiles_ampere_k / 2
        for (unsigned pair = 0; pair != nk_attention_backward_tiles_ampere_k / 2; ++pair) {
            if ((pair_first + pair) * 2 >= depth_tiles) continue;
            unsigned const offset = (row_group * 16 + a_row) * row_stride + (pair_first + pair) * 32 + a_column;
            nk_u32_t gradients[4], queries[4];
            nk_load_matrices_x4_transposed_ampere_(nk_shared_address_ampere_(gradients_shared + offset), gradients);
            nk_load_matrices_x4_transposed_ampere_(nk_shared_address_ampere_(queries_shared + offset), queries);
            nk_mma_bf16_ampere_(value_gradient[pair * 2], weights, gradients[0], gradients[1]);
            nk_mma_bf16_ampere_(value_gradient[pair * 2 + 1], weights, gradients[2], gradients[3]);
            nk_mma_bf16_ampere_(key_gradient[pair * 2], score_gradients, queries[0], queries[1]);
            nk_mma_bf16_ampere_(key_gradient[pair * 2 + 1], score_gradients, queries[2], queries[3]);
        }
    }
    return unseen_non_finite;
}

/** Adds the staged panel of keys from @p position_first to this warp's 16 rows' query gradients in
 *  the slice from pair @p pair_first: S = Q · Kᵀ and dP = dO · Vᵀ over the full depth, rows on
 *  fragment rows, then dQ += dS · K. Returns whether a pair the rows do not see met a non-finite
 *  operand, as @c nk_attention_backward_weights_ampere_ says. */
NUMKONG_DEVICE int nk_attention_backward_add_query_keys_ampere_(
    nk_attention_backward_arguments_t const *arguments, nk_byte_t const *keys_shared, nk_byte_t const *values_shared,
    nk_byte_t const *queries_shared, nk_byte_t const *gradients_shared, nk_attention_backward_rows_ampere_t const *rows,
    unsigned row_stride, unsigned depth_steps, unsigned depth_tiles, unsigned position_first, unsigned pair_first,
    nk_fui32_t query_gradient[nk_attention_backward_tiles_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned const a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_column = (lane >> 4) * 16;
    unsigned const b_row = (lane & 7) + (lane >> 4) * 8, b_column = ((lane >> 3) & 1) * 16;
    nk_fui32_t scores[2 * nk_attention_position_groups_ampere_k][4],
        weight_gradients[2 * nk_attention_position_groups_ampere_k][4];
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            scores[tile][element].u = 0, weight_gradients[tile][element].u = 0;
    for (unsigned step = 0; step < depth_steps; ++step) {
        unsigned const a_offset = (warp * 16 + a_row) * row_stride + step * 32 + a_column;
        nk_u32_t queries[4], gradients[4];
        nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(queries_shared + a_offset), queries);
        nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(gradients_shared + a_offset), gradients);
#pragma unroll nk_attention_position_groups_ampere_k
        for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
            unsigned const b_offset = (position_group * 16 + b_row) * row_stride + step * 32 + b_column;
            nk_u32_t keys[4], values[4];
            nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(keys_shared + b_offset), keys);
            nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(values_shared + b_offset), values);
            nk_mma_bf16_ampere_(scores[position_group * 2], queries, keys[0], keys[1]);
            nk_mma_bf16_ampere_(scores[position_group * 2 + 1], queries, keys[2], keys[3]);
            nk_mma_bf16_ampere_(weight_gradients[position_group * 2], gradients, values[0], values[1]);
            nk_mma_bf16_ampere_(weight_gradients[position_group * 2 + 1], gradients, values[2], values[3]);
        }
    }
    int unseen_non_finite = 0;
#pragma unroll nk_attention_position_groups_ampere_k
    for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
        nk_u32_t weights[4], score_gradients[4];
        unseen_non_finite |= nk_attention_backward_weights_ampere_(
            scores + position_group * 2, weight_gradients + position_group * 2, rows, warp * 16,
            position_first + position_group * 16, 0, arguments->scale2, weights, score_gradients);
#pragma unroll nk_attention_backward_tiles_ampere_k / 2
        for (unsigned pair = 0; pair != nk_attention_backward_tiles_ampere_k / 2; ++pair) {
            if ((pair_first + pair) * 2 >= depth_tiles) continue;
            nk_u32_t keys[4];
            nk_load_matrices_x4_transposed_ampere_(
                nk_shared_address_ampere_(keys_shared + (position_group * 16 + a_row) * row_stride +
                                          (pair_first + pair) * 32 + a_column),
                keys);
            nk_mma_bf16_ampere_(query_gradient[pair * 2], score_gradients, keys[0], keys[1]);
            nk_mma_bf16_ampere_(query_gradient[pair * 2 + 1], score_gradients, keys[2], keys[3]);
        }
    }
    return unseen_non_finite;
}

/** The key and value gradients of every task of the window, a block per 64 keys: each warp owns 16
 *  keys and walks the 64-row chunks of folded rows that see any of the block's keys, accumulating
 *  dV += Pᵀ · dO and dK += dSᵀ · Q in registers a slice of columns at a time and writing each of
 *  them once at the end. */
NUMKONG_DEVICE void nk_attention_backward_keys_ampere_(nk_attention_backward_arguments_t const *arguments) {
    extern __shared__ __align__(128) unsigned char nk_attention_shared_ampere_[];
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, fragment_row = lane >> 2;

    nk_size_t const depth = arguments->depth, group = arguments->head_count / arguments->key_value_head_count;
    unsigned const row_bytes = (unsigned)nk_size_round_up_to_multiple_(depth * 2, nk_attention_step_bytes_k);
    unsigned const row_stride = row_bytes + nk_attention_row_padding_ampere_k;
    unsigned const depth_steps = row_bytes / nk_attention_step_bytes_k, depth_tiles = row_bytes / 16;
    unsigned const slices = nk_u32_divide_round_up_(depth_tiles, nk_attention_backward_tiles_ampere_k);
    unsigned char *keys_shared = nk_attention_shared_ampere_;
    unsigned char *values_shared = keys_shared + nk_attention_panel_k * row_stride;
    unsigned char *queries_shared = values_shared + nk_attention_panel_k * row_stride;
    unsigned char *gradients_shared = queries_shared + nk_attention_panel_k * row_stride;
    nk_attention_backward_rows_ampere_t *rows =
        (nk_attention_backward_rows_ampere_t *)(gradients_shared + nk_attention_panel_k * row_stride);
    nk_size_t const gradient_floats = arguments->key_value_gradient_stride / sizeof(nk_f32_t);

    // Blocks take every grid-th 64-key block of the window's tasks in turn.
    nk_size_t segment_first = arguments->tasks_begin / arguments->key_value_head_count, items_before = 0;
    nk_size_t task_index, block;
    for (nk_size_t item = blockIdx.x; nk_attention_backward_next_cuda_(
             arguments, 1, nk_attention_panel_k, &segment_first, &items_before, item, &task_index, &block);
         item += gridDim.x) {
        nk_attention_backward_task_t const task = nk_attention_backward_task_simt_(arguments, task_index, row_bytes);
        nk_size_t const folded_rows = group * task.rows;
        unsigned const key_first = (unsigned)block * nk_attention_panel_k;
        nk_wait_async_ampere_(0);
        // Every warp is done with the previous block's panels.
        __syncthreads();
        nk_attention_stage_rows_ampere_(keys_shared, task.keys_plane, key_first, nk_attention_panel_k, row_bytes);
        nk_attention_stage_rows_ampere_(values_shared, task.values_plane, key_first, nk_attention_panel_k, row_bytes);
        nk_commit_async_ampere_();

        int unseen_non_finite = 0;
        for (unsigned slice = 0; slice < slices; ++slice) {
            unsigned const pair_first = slice * nk_attention_backward_tiles_ampere_k / 2;
            nk_fui32_t key_gradient[nk_attention_backward_tiles_ampere_k][4],
                value_gradient[nk_attention_backward_tiles_ampere_k][4];
            nk_attention_backward_clear_ampere_(key_gradient);
            nk_attention_backward_clear_ampere_(value_gradient);

            for (nk_size_t first = 0; first < folded_rows; first += nk_attention_panel_k) {
                nk_size_t const last =
                    (first + nk_attention_panel_k < folded_rows ? first + nk_attention_panel_k : folded_rows) - 1;
                nk_size_t span_begin, span_end;
                nk_attention_backward_span_ampere_(arguments, &task, first, last, &span_begin, &span_end);
                if (span_begin >= key_first + nk_attention_panel_k || span_end <= key_first) continue;
                // Every warp is done with the previous chunk's rows.
                __syncthreads();
                nk_attention_backward_fill_rows_ampere_(
                    arguments, &task, first, first / group, (unsigned)(first % group), nk_attention_panel_k,
                    row_bytes / 16, 0, row_stride, queries_shared, gradients_shared, rows, 1, threadIdx.x, blockDim.x);
                nk_commit_async_ampere_();
                nk_wait_async_ampere_(0);
                __syncthreads();

                unseen_non_finite |= nk_attention_backward_add_key_rows_ampere_(
                    arguments, keys_shared, values_shared, queries_shared, gradients_shared, rows, row_stride,
                    depth_steps, depth_tiles, key_first, first, folded_rows, pair_first, key_gradient, value_gradient);
            }

#pragma unroll 2
            for (unsigned half = 0; half != 2; ++half) {
                unsigned const position = key_first + warp * 16 + fragment_row + half * 8;
                if (position >= task.length) continue;
                nk_size_t const first = (task.key_first + position) * gradient_floats + task.key_value_head * depth;
                nk_attention_backward_store_keys_ampere_(arguments->key_gradient + first,
                                                         arguments->value_gradient + first, key_gradient,
                                                         value_gradient, half, pair_first, depth, arguments->scale);
            }
        }
        // An unseen pair met a non-finite operand and its zero weight made NaN: redo pair by pair.
        if (__syncthreads_or(unseen_non_finite))
            for (unsigned position = key_first + warp;
                 position < key_first + nk_attention_panel_k && position < task.length; position += blockDim.x >> 5)
                nk_attention_backward_key_bf16_cuda_(arguments, &task, row_bytes, position, lane, 32);
    }
    // A last block of keys that no row chunk sees leaves its panel copies in flight.
    nk_wait_async_ampere_(0);
}

/** The query gradients of every task of the window, a block per 64 folded rows: each warp owns 16
 *  rows and walks the 64-key panels they see, accumulating dQ += dS · K in registers a slice of
 *  columns at a time. */
NUMKONG_DEVICE void nk_attention_backward_queries_ampere_(nk_attention_backward_arguments_t const *arguments) {
    extern __shared__ __align__(128) unsigned char nk_attention_shared_ampere_[];
    unsigned const lane = threadIdx.x & 31, warp = threadIdx.x >> 5, fragment_row = lane >> 2;

    nk_size_t const depth = arguments->depth, group = arguments->head_count / arguments->key_value_head_count;
    unsigned const row_bytes = (unsigned)nk_size_round_up_to_multiple_(depth * 2, nk_attention_step_bytes_k);
    unsigned const row_stride = row_bytes + nk_attention_row_padding_ampere_k;
    unsigned const depth_steps = row_bytes / nk_attention_step_bytes_k, depth_tiles = row_bytes / 16;
    unsigned const slices = nk_u32_divide_round_up_(depth_tiles, nk_attention_backward_tiles_ampere_k);
    unsigned char *keys_shared = nk_attention_shared_ampere_;
    unsigned char *values_shared = keys_shared + nk_attention_panel_k * row_stride;
    unsigned char *queries_shared = values_shared + nk_attention_panel_k * row_stride;
    unsigned char *gradients_shared = queries_shared + nk_attention_panel_k * row_stride;
    nk_attention_backward_rows_ampere_t *rows =
        (nk_attention_backward_rows_ampere_t *)(gradients_shared + nk_attention_panel_k * row_stride);

    nk_size_t segment_first = arguments->tasks_begin / arguments->key_value_head_count, items_before = 0;
    nk_size_t task_index, chunk;
    for (nk_size_t item = blockIdx.x; nk_attention_backward_next_cuda_(
             arguments, 0, nk_attention_panel_k, &segment_first, &items_before, item, &task_index, &chunk);
         item += gridDim.x) {
        nk_attention_backward_task_t const task = nk_attention_backward_task_simt_(arguments, task_index, row_bytes);
        nk_size_t const folded_rows = group * task.rows;
        nk_size_t const first = chunk * nk_attention_panel_k;
        nk_size_t const last =
            (first + nk_attention_panel_k < folded_rows ? first + nk_attention_panel_k : folded_rows) - 1;
        nk_size_t span_begin, span_end;
        nk_attention_backward_span_ampere_(arguments, &task, first, last, &span_begin, &span_end);
        unsigned const panel_first = (unsigned)(span_begin / nk_attention_panel_k);
        unsigned const panel_end = span_begin < span_end
                                       ? (unsigned)nk_size_divide_round_up_(span_end, nk_attention_panel_k)
                                       : panel_first;
        // Warps are done with the last chunk's rows and panels, and no copy still lands in them.
        nk_wait_async_ampere_(0);
        __syncthreads();
        nk_attention_backward_fill_rows_ampere_(arguments, &task, first, first / group, (unsigned)(first % group),
                                                nk_attention_panel_k, row_bytes / 16, 0, row_stride, queries_shared,
                                                gradients_shared, rows, 1, threadIdx.x, blockDim.x);
        nk_commit_async_ampere_();
        int const warp_live = first + warp * 16 < folded_rows;

        int unseen_non_finite = 0;
        for (unsigned slice = 0; slice < slices; ++slice) {
            unsigned const pair_first = slice * nk_attention_backward_tiles_ampere_k / 2;
            nk_fui32_t query_gradient[nk_attention_backward_tiles_ampere_k][4];
            nk_attention_backward_clear_ampere_(query_gradient);

            for (unsigned panel_index = panel_first; panel_index < panel_end; ++panel_index) {
                unsigned const position_first = panel_index * nk_attention_panel_k;
                // The rows have landed, and every warp is done with the previous panels.
                __syncthreads();
                nk_attention_stage_rows_ampere_(keys_shared, task.keys_plane, position_first, nk_attention_panel_k,
                                                row_bytes);
                nk_attention_stage_rows_ampere_(values_shared, task.values_plane, position_first, nk_attention_panel_k,
                                                row_bytes);
                nk_commit_async_ampere_();
                nk_wait_async_ampere_(0);
                __syncthreads();
                if (!warp_live) continue;
                unseen_non_finite |= nk_attention_backward_add_query_keys_ampere_(
                    arguments, keys_shared, values_shared, queries_shared, gradients_shared, rows, row_stride,
                    depth_steps, depth_tiles, position_first, pair_first, query_gradient);
            }

#pragma unroll 2
            for (unsigned half = 0; half != 2; ++half) {
                nk_size_t const folded = first + warp * 16 + fragment_row + half * 8, query = folded / group;
                if (query >= task.rows) continue;
                nk_size_t const token = arguments->query_offsets[task.segment] + query;
                nk_size_t const head = task.key_value_head * group + folded % group;
                nk_f32_t *destination = (nk_f32_t *)nk_advance_bytes_(arguments->query_gradient,
                                                                      token * arguments->query_gradient_stride) +
                                        head * depth;
                nk_attention_backward_store_queries_ampere_(destination, query_gradient, half, pair_first, depth,
                                                            arguments->scale);
            }
        }
        // An unseen pair met a non-finite operand and its zero weight made NaN: redo row by row.
        if (__syncthreads_or(unseen_non_finite))
            for (nk_size_t folded = first + warp; folded < first + nk_attention_panel_k && folded < folded_rows;
                 folded += blockDim.x >> 5)
                nk_attention_backward_query_bf16_cuda_(arguments, &task, row_bytes,
                                                       task.key_value_head * group + folded % group, folded / group,
                                                       lane, 32);
    }
    // A last chunk without key panels leaves its row copies in flight.
    nk_wait_async_ampere_(0);
}

#pragma endregion Backward

#pragma region Launch

/** Bytes a position split's warps merge their outputs through, a narrow head's tiles at once. */
NUMKONG_INLINE nk_size_t nk_attention_merge_bytes_ampere_(void) {
    return 3 * nk_attention_merge_tiles_ampere_k * 4 * 32 * sizeof(nk_f32_t) + 3 * 2 * 2 * 32 * sizeof(nk_f32_t);
}

/** Places the panel buffers of a width in dynamic shared memory, returning the bytes
 *  a block needs. */
NUMKONG_INLINE nk_size_t nk_attention_shared_layout_ampere_(nk_size_t element_bytes, nk_size_t row_bytes, int native,
                                                            nk_attention_width_t width, nk_size_t depth,
                                                            nk_attention_arguments_t *arguments) {
    nk_size_t const row_stride = row_bytes + nk_attention_row_padding_ampere_k,
                    depth_padded = nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k) /
                                   element_bytes;
    nk_size_t const keys_narrow = nk_attention_panel_k * row_stride;
    nk_size_t const keys_wide = nk_attention_wide_panel_ampere_k * row_stride;
    nk_size_t const values_narrow = element_bytes == 2 ? keys_narrow : depth_padded * nk_attention_panel_k;
    nk_size_t const values_wide = element_bytes == 2 ? keys_wide : depth_padded * nk_attention_wide_panel_ampere_k;
    nk_size_t const queries_block = nk_attention_block_rows_k * row_stride;
    nk_size_t const queries_warp = nk_attention_warp_rows_ampere_k * row_stride;
    nk_size_t const combine = nk_attention_merge_bytes_ampere_();
    nk_size_t pipeline;
    arguments->key_offset[nk_attention_split_rows_k] = arguments->key_offset[nk_attention_split_positions_k] = 0;
    if (width == nk_attention_width_128_k && native) {
        // Q is staged in the V buffer, read into registers before the first V lands.
        arguments->value_offset[nk_attention_split_rows_k] = (nk_u32_t)keys_narrow;
        arguments->value_offset[nk_attention_split_positions_k] = (nk_u32_t)keys_narrow;
        arguments->query_offset[nk_attention_split_rows_k] = (nk_u32_t)keys_narrow;
        arguments->query_offset[nk_attention_split_positions_k] = (nk_u32_t)keys_narrow;
        pipeline = keys_narrow + (values_narrow > queries_block ? values_narrow : queries_block);
    }
    else if (width == nk_attention_width_128_k) {
        arguments->value_offset[nk_attention_split_rows_k] = (nk_u32_t)keys_narrow;
        arguments->value_offset[nk_attention_split_positions_k] = (nk_u32_t)keys_narrow;
        arguments->query_offset[nk_attention_split_rows_k] = (nk_u32_t)(keys_narrow + values_narrow);
        arguments->query_offset[nk_attention_split_positions_k] = (nk_u32_t)(keys_narrow + values_narrow);
        pipeline = keys_narrow + values_narrow + queries_block;
    }
    else {
        arguments->value_offset[nk_attention_split_rows_k] = (nk_u32_t)keys_wide;
        arguments->query_offset[nk_attention_split_rows_k] = (nk_u32_t)(keys_wide + values_wide);
        arguments->value_offset[nk_attention_split_positions_k] = (nk_u32_t)keys_narrow;
        arguments->query_offset[nk_attention_split_positions_k] = (nk_u32_t)(keys_narrow + values_narrow);
        nk_size_t const rows_bytes = keys_wide + values_wide + queries_block;
        nk_size_t const positions_bytes = keys_narrow + values_narrow + queries_warp;
        pipeline = rows_bytes > positions_bytes ? rows_bytes : positions_bytes;
    }
    return pipeline > combine ? pipeline : combine;
}

/**
 *  @brief Validates the contract and launches the kernel for the depth's width with as many blocks
 *      as stay resident.
 *  @param[in] element_bytes Bytes of one input element: 2 or 1.
 *  @param[in] row_bytes Bytes of a pack row, as @c nk_attention_row_bytes_simt_ gives them.
 *  @param[in] native Whether the MMAs take the input codes themselves, which lets Q wait in
 *      registers, or E4M3 converted to F16 first.
 *  @param[in] score_scale Undoes the power of two that converting Q and K puts on scores, or 1.
 *  @param[in] output_scale Undoes the power of two that converting V puts on the output, or 1.
 */
NUMKONG_INLINE nk_status_t nk_attention_launch_ampere_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, nk_size_t element_bytes,
    nk_size_t row_bytes, int native, void const *queries, void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp,
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_f32_t score_scale,
    nk_f32_t output_scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin, nk_size_t tasks_end,
    nk_stream_t stream) {
    if (((nk_size_t)packed & 15) || (((nk_size_t)output | output_stride) & 3)) return nk_misaligned_k;
    if (key_value_head_count == 0 || head_count % key_value_head_count != 0) return nk_unexpected_dimensions_k;
    if (tasks_begin >= tasks_end || depth == 0) return nk_success_k;
    nk_attention_arguments_t arguments = nk_attention_arguments_init_simt_(
        queries, packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,
        query_stride, output_stride, scale, score_scale, output_scale, keys_before, keys_after, tasks_begin, tasks_end);
    if (depth > nk_attention_wide_depth_ampere_k)
        return nk_launch_resident_cuda_(fallback_kernel, nk_attention_threads_k, 0, NUMKONG_SIZE_MAX, &arguments,
                                        stream);
    nk_attention_width_t const width = depth <= nk_attention_narrow_depth_ampere_k ? nk_attention_width_128_k
                                                                                   : nk_attention_width_256_k;
    nk_size_t const shared_bytes = nk_attention_shared_layout_ampere_(element_bytes, row_bytes, native, width, depth,
                                                                      &arguments);
    return nk_launch_resident_cuda_(width == nk_attention_width_128_k ? narrow_kernel : wide_kernel,
                                    nk_attention_threads_k, shared_bytes, NUMKONG_SIZE_MAX, &arguments, stream);
}

/** The launch for BF16: native BF16 MMAs. */
NUMKONG_INLINE nk_status_t nk_attention_launch_bf16_ampere_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, void const *queries,
    void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count,
    nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_size_t query_stride,
    nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_launch_ampere_(
        narrow_kernel, wide_kernel, fallback_kernel, 2, nk_attention_row_bytes_simt_(nk_bf16_k, depth), 1, queries,
        packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,
        query_stride, output_stride, scale, 1.0f, 1.0f, keys_before, keys_after, tasks_begin, tasks_end, stream);
}

/** The launch for F16: native F16 MMAs. */
NUMKONG_INLINE nk_status_t nk_attention_launch_f16_ampere_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, void const *queries,
    void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count,
    nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_size_t query_stride,
    nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_launch_ampere_(
        narrow_kernel, wide_kernel, fallback_kernel, 2, nk_attention_row_bytes_simt_(nk_f16_k, depth), 1, queries,
        packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,
        query_stride, output_stride, scale, 1.0f, 1.0f, keys_before, keys_after, tasks_begin, tasks_end, stream);
}

/** The launch for E4M3: F16 MMAs on E4M3 converted first. */
NUMKONG_INLINE nk_status_t nk_attention_launch_e4m3_ampere_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, void const *queries,
    void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count,
    nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_size_t query_stride,
    nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_launch_ampere_(
        narrow_kernel, wide_kernel, fallback_kernel, 1, nk_attention_row_bytes_simt_(nk_e4m3_k, depth), 0, queries,
        packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,
        query_stride, output_stride, scale, 65536.0f, 256.0f, keys_before, keys_after, tasks_begin, tasks_end, stream);
}

/** The launch for I8: exact integer MMAs. */
NUMKONG_INLINE nk_status_t nk_attention_launch_i8_ampere_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, void const *queries,
    void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count,
    nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_size_t query_stride,
    nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_launch_ampere_(
        narrow_kernel, wide_kernel, fallback_kernel, 1, nk_attention_row_bytes_simt_(nk_i8_k, depth), 1, queries,
        packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,
        query_stride, output_stride, scale, 1.0f, 1.0f, keys_before, keys_after, tasks_begin, tasks_end, stream);
}

/** Places the NVFP4 buffers of a width in dynamic shared memory, returning the bytes a block needs:
 *  K, V and Q panels sized to NVFP4 rows, the rows split's decoded V panel at the end of the
 *  block's memory past its own buffers, and the positions split's two V panels. */
NUMKONG_INLINE nk_size_t nk_attention_shared_layout_nvfp4_ampere_(nk_attention_width_t width, nk_size_t depth,
                                                                  nk_attention_arguments_t *arguments) {
    nk_size_t const row_stride = nk_attention_row_bytes_simt_(nk_nvfp4_k, depth) + nk_attention_row_padding_ampere_k;
    nk_size_t const rows_panel = width == nk_attention_width_128_k ? (nk_size_t)nk_attention_panel_k
                                                                   : nk_attention_wide_panel_ampere_k;
    nk_size_t const rows_keys = rows_panel * row_stride, rows_queries = nk_attention_block_rows_k * row_stride;
    nk_size_t const rows_values = nk_attention_values_bytes_nvfp4_ampere_(depth, rows_panel);
    nk_size_t const positions_keys = nk_attention_panel_k * row_stride;
    nk_size_t const positions_queries = nk_attention_warp_rows_ampere_k * row_stride;
    nk_size_t const positions_values = nk_attention_values_bytes_nvfp4_ampere_(depth, nk_attention_panel_k);
    // A narrow head's rows split stages Q in the V buffer, read into registers before V lands.
    int const queries_in_values = width == nk_attention_width_128_k;
    arguments->key_offset[nk_attention_split_rows_k] = arguments->key_offset[nk_attention_split_positions_k] = 0;
    arguments->value_offset[nk_attention_split_rows_k] = (nk_u32_t)rows_keys;
    arguments->query_offset[nk_attention_split_rows_k] = (nk_u32_t)(queries_in_values ? rows_keys
                                                                                      : rows_keys + rows_values);
    arguments->query_offset[nk_attention_split_positions_k] = (nk_u32_t)positions_keys;
    arguments->value_offset[nk_attention_split_positions_k] = (nk_u32_t)(positions_keys + positions_queries);
    nk_size_t const rows_end = queries_in_values ? rows_keys + (rows_values > rows_queries ? rows_values : rows_queries)
                                                 : rows_keys + rows_values + rows_queries;
    nk_size_t const rows_bytes = rows_end + rows_panel * nk_attention_decoded_stride_nvfp4_ampere_(depth);
    nk_size_t const positions_bytes = positions_keys + positions_queries + 2 * positions_values;
    nk_size_t const merge_bytes = nk_attention_merge_bytes_ampere_();
    nk_size_t const pipeline = rows_bytes > positions_bytes ? rows_bytes : positions_bytes;
    return pipeline > merge_bytes ? pipeline : merge_bytes;
}

/** The launch for NVFP4 on the Ampere layout, with the query scales the kernels read. */
NUMKONG_INLINE nk_status_t nk_attention_launch_nvfp4_ampere_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, nk_cross_operand_t const *queries,
    void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count,
    nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_size_t query_stride,
    nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    if (((nk_size_t)packed & 15) || (((nk_size_t)output | output_stride) & 3)) return nk_misaligned_k;
    if (key_value_head_count == 0 || head_count % key_value_head_count != 0) return nk_unexpected_dimensions_k;
    if (tasks_begin >= tasks_end || depth == 0) return nk_success_k;
    nk_attention_arguments_t arguments = nk_attention_arguments_init_simt_(
        queries->elements, packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets,
        query_token_count, query_stride, output_stride, scale, 1.0f, 1.0f, keys_before, keys_after, tasks_begin,
        tasks_end);
    arguments.query_scales = queries->scales, arguments.query_scales_stride = queries->scales_stride;
    arguments.query_tensor_scale = queries->tensor_scale;
    if (depth > nk_attention_wide_depth_ampere_k)
        return nk_launch_resident_cuda_(fallback_kernel, nk_attention_threads_k, 0, NUMKONG_SIZE_MAX, &arguments,
                                        stream);
    nk_attention_width_t const width = depth <= nk_attention_narrow_depth_ampere_k ? nk_attention_width_128_k
                                                                                   : nk_attention_width_256_k;
    nk_size_t const shared_bytes = nk_attention_shared_layout_nvfp4_ampere_(width, depth, &arguments);
    return nk_launch_resident_cuda_(width == nk_attention_width_128_k ? narrow_kernel : wide_kernel,
                                    nk_attention_threads_k, shared_bytes, NUMKONG_SIZE_MAX, &arguments, stream);
}

/** Launches the BF16 backward kernels of Ampere and later with as many blocks as stay resident,
 *  after @p prepare_kernel, where Q and dQ rows align for 16-byte copies, or, with no shared
 *  memory, a block per task of the @c cuda loops for heads too deep for the tensor cores or for
 *  the device's shared memory. Each tier wraps @ref nk_attention_backward_prepare_ampere_ as its
 *  own @p prepare_kernel. */
NUMKONG_INLINE nk_status_t nk_attention_backward_launch_kernels_ampere_(
    void const *prepare_kernel, void const *keys_kernel, void const *queries_kernel,
    nk_attention_backward_arguments_t arguments, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    nk_size_t const shared_bytes = nk_attention_backward_shared_ampere_(arguments.depth);
    int shared_limit = 0;
    nk_status_t const status = nk_device_attribute_cuda_(cudaDevAttrMaxSharedMemoryPerBlockOptin, &shared_limit,
                                                         stream);
    if (status != nk_success_k) return status;
    if (arguments.depth > nk_attention_backward_depth_ampere_k || shared_bytes > (nk_size_t)shared_limit)
        return nk_attention_backward_launch_cuda_(keys_kernel, queries_kernel, arguments, workspace, workspace_bytes,
                                                  stream);
    arguments.prepared = arguments.depth % 8 == 0 &&
                         (((nk_size_t)arguments.queries | arguments.query_stride | (nk_size_t)arguments.query_gradient |
                           arguments.query_gradient_stride) &
                          15) == 0;
    return nk_attention_backward_launch_kernels_cuda_(arguments.prepared ? prepare_kernel : NUMKONG_NULL, keys_kernel,
                                                      queries_kernel, nk_attention_threads_k, shared_bytes,
                                                      NUMKONG_SIZE_MAX, arguments, stream);
}

#pragma endregion Launch

/*  Later generations read the helpers above and emit only their own kernels. */
#if NUMKONG_TARGET_AMPERE
#if NUMKONG_FAMILY_ATTENTION

/** @ref nk_attention_pack_directory_cuda_ as the Ampere tier's kernel, which its packs launch. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_pack_directory_ampere_kernel_(unsigned char *packed, nk_size_t key_value_head_count, nk_size_t depth,
                                               nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                               nk_size_t segment_count, nk_size_t row_bytes, nk_size_t directory_bytes,
                                               nk_capability_t capability) {
    nk_attention_pack_directory_cuda_(packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                      row_bytes, directory_bytes, capability);
}

#pragma region Instantiations

#if NUMKONG_DTYPE_BF16
nk_define_attention_pack_size_simt_(bf16, ampere)
nk_define_attention_packed_shape_cuda_(bf16, ampere)
nk_define_attention_pack_cuda_(bf16, ampere, bf16)
nk_define_attention_append_cuda_(bf16, ampere, bf16)
nk_define_attention_packed_simt_(bf16, ampere, cuda)

/** @ref nk_attention_backward_prepare_ampere_ as the Ampere tier's kernel. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_backward_prepare_ampere_kernel_(nk_attention_backward_arguments_t arguments) {
    nk_attention_backward_prepare_ampere_(&arguments);
}

/** @ref nk_attention_backward_launch_kernels_ampere_ over the tier's own preparing kernel. */
NUMKONG_INLINE nk_status_t nk_attention_backward_launch_ampere_(void const *keys_kernel, void const *queries_kernel,
                                                                nk_attention_backward_arguments_t arguments,
                                                                void *workspace, nk_size_t workspace_bytes,
                                                                nk_stream_t stream) {
    return nk_attention_backward_launch_kernels_ampere_((void const *)nk_attention_backward_prepare_ampere_kernel_,
                                                        keys_kernel, queries_kernel, arguments, workspace,
                                                        workspace_bytes, stream);
}

/** Both BF16 backward kernels: tensor cores when the launch gives them shared memory, the
 *  @c cuda kernels' loops when it does not. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_backward_keys_bf16_ampere_kernel_(nk_attention_backward_arguments_t arguments) {
    if (nk_dynamic_shared_bytes_ampere_()) nk_attention_backward_keys_ampere_(&arguments);
    else nk_attention_backward_keys_bf16_cuda_(&arguments);
}
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_backward_queries_bf16_ampere_kernel_(nk_attention_backward_arguments_t arguments) {
    if (nk_dynamic_shared_bytes_ampere_()) nk_attention_backward_queries_ampere_(&arguments);
    else nk_attention_backward_queries_bf16_cuda_(&arguments);
}
nk_define_attention_backward_cuda_(bf16, ampere, bf16, nk_attention_backward_launch_ampere_,
                                   nk_attention_backward_workspace_size_cuda_)
#endif

#if NUMKONG_DTYPE_F16
nk_define_attention_pack_size_simt_(f16, ampere)
nk_define_attention_packed_shape_cuda_(f16, ampere)
nk_define_attention_pack_cuda_(f16, ampere, f16)
nk_define_attention_append_cuda_(f16, ampere, f16)
nk_define_attention_packed_simt_(f16, ampere, cuda)
#endif

#if NUMKONG_DTYPE_E4M3
nk_define_attention_pack_size_simt_(e4m3, ampere)
nk_define_attention_packed_shape_cuda_(e4m3, ampere)
nk_define_attention_pack_cuda_(e4m3, ampere, e4m3)
nk_define_attention_append_cuda_(e4m3, ampere, e4m3)
nk_define_attention_packed_simt_(e4m3, ampere, cuda)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_attention_pack_size_simt_(nvfp4, ampere)
nk_define_attention_packed_shape_cuda_(nvfp4, ampere)
nk_define_attention_pack_cuda_(nvfp4, ampere, nvfp4)
nk_define_attention_append_cuda_(nvfp4, ampere, nvfp4)
nk_define_attention_packed_scaled_simt_(nvfp4, ampere, cuda, nk_attention_launch_nvfp4_ampere_)
#endif

#if NUMKONG_DTYPE_I8
nk_define_attention_pack_size_simt_(i8, ampere)
nk_define_attention_packed_shape_cuda_(i8, ampere)
nk_define_attention_pack_cuda_(i8, ampere, i8)
nk_define_attention_append_cuda_(i8, ampere, i8)
nk_define_attention_packed_simt_(i8, ampere, cuda)
#endif

#pragma endregion Instantiations
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_AMPERE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_AMPERE_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_ATTENTION_AMPERE_CUH
