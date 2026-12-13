/**
 *  @file include/numkong/attention/blackwellrtx.cuh
 *  @author Ash Vardanian
 *  @date September 22, 2026
 *  @brief Ragged attention for the NVIDIA compute capability 12.x family.
 *
 *  @sa c/numkong/attention.h
 *  @sa include/numkong/attention/ampere.cuh
 *
 *  The Ampere tile with E4M3 going to the tensor cores as it is: S takes one
 *  <tt>mma.m16n8k32.kind::f8f6f4</tt> per 16 × 8 scores, at twice the F16 rate, and P is quantized to
 *  e4m3(256 · p) for the same instruction against the transposed V codes. The × 256 keeps every
 *  weight down to 2⁻¹⁴ of the row maximum in E4M3's normal range, and the row sum adds the
 *  dequantized weights, so 256 cancels in the normalization. BF16 and I8 reuse Ampere's kernels.
 *
 *  NVFP4 takes <tt>mma.m16n8k64.kind::mxf4nvf4</tt> for both products, accumulating in F32. S reads the
 *  UE4M3 block scales of Q and K as they are, and the tensor scales enter the scores as an F32
 *  mantissa product and a power of two. P · V folds each position's V block scale into its
 *  probability, one 16-element depth block at a time. Each lane first takes over 8 consecutive
 *  positions of its rows, so every 16 positions form one block of the MMA's reduction, which rounds
 *  to E2M1 under its own power of two and UE4M3 scale and takes its own MMA, its partial returning
 *  to the F32 accumulator times the inverse power. The row maximum stays the F32 tensor scale as
 *  the online softmax keeps it, and V's codes go in at unit scale, each lane picking every other
 *  byte of 8 from V's 16-position permutation.
 */
#ifndef NUMKONG_ATTENTION_BLACKWELLRTX_CUH
#define NUMKONG_ATTENTION_BLACKWELLRTX_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_BLACKWELLRTX_

#include "numkong/attention/ampere.cuh"
#include "numkong/attention/ada.cuh"     // `nk_attention_weights_e4m3_ada_`
#include "numkong/dots/blackwellrtx.cuh" // `nk_mma_e4m3_blackwellrtx_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Fragments

NUMKONG_DEVICE void nk_attention_scores_e4m3_blackwellrtx_(nk_fui32_t scores[2][4], nk_u32_t const query[8],
                                                           nk_u32_t const keys[4]) {
    nk_mma_e4m3_blackwellrtx_(scores[0], query, keys[0], keys[1]);
    nk_mma_e4m3_blackwellrtx_(scores[1], query, keys[2], keys[3]);
}

/** NVFP4 depth steps of 64 elements that a narrow head keeps in registers. */
enum { nk_attention_query_steps_nvfp4_blackwellrtx_k = nk_attention_narrow_depth_ampere_k / 64 };

/** Rounds 8 F32 values to E2M1 codes, the first in the low nibble, saturating at 6. */
NUMKONG_DEVICE nk_u32_t nk_f32x8_to_e2m1x8_blackwellrtx_(nk_f32_t const values[8]) {
    nk_u32_t codes;
    asm("{\n"                                          //
        ".reg .b8 byte0, byte1, byte2, byte3;\n"       //
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n" //
        "cvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n" //
        "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n" //
        "cvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n" //
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"  //
        "}\n"
        : "=r"(codes)
        : "f"(values[0]), "f"(values[1]), "f"(values[2]), "f"(values[3]), "f"(values[4]), "f"(values[5]),
          "f"(values[6]), "f"(values[7]));
    return codes;
}

/** The code of the smallest UE4M3 scale reaching @p value, with the reciprocal of that scale in
 *  @p inverse, or zero for a zero scale. */
NUMKONG_DEVICE nk_u32_t nk_ue4m3_ceiling_blackwellrtx_(nk_f32_t value, nk_f32_t *inverse) {
    nk_u32_t code = nk_f32x2_to_e4m3x2_ada_(value, 0.0f) & 0xFFu;
    nk_f32_t scale = __half2float(__ushort_as_half((unsigned short)nk_e4m3x2_to_f16x2_ada_((unsigned short)code)));
    if (scale < value) {
        code += 1;
        scale = __half2float(__ushort_as_half((unsigned short)nk_e4m3x2_to_f16x2_ada_((unsigned short)code)));
    }
    *inverse = scale > 0 ? __frcp_rn(scale) : 0.0f;
    return code;
}

/** The UE4M3 scales of the four 16-element blocks of depth step @p step of a staged NVFP4 row, the
 *  lowest in the low byte, zero past the row's last block so the codes there add nothing. */
NUMKONG_DEVICE nk_u32_t nk_attention_step_scales_nvfp4_blackwellrtx_(nk_byte_t const *row, unsigned depth,
                                                                     unsigned step) {
    unsigned const blocks = depth / 16, first = step * 4;
    nk_u32_t const scales = *(nk_u32_t const *)(row + depth / 2 + first);
    return blocks >= first + 4 ? scales : scales & ((1u << ((blocks - first) * 8)) - 1u);
}

#pragma endregion Fragments

#pragma region Tile

/** Scores this warp's rows against the chunk's position groups into @p tile_scores, taking Q from
 *  @p query_registers when @p queries_in_registers and from shared memory otherwise. */
NUMKONG_DEVICE void nk_attention_chunk_scores_e4m3_blackwellrtx_(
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
                nk_attention_scores_e4m3_blackwellrtx_(tile_scores + position_group * 2, query_registers[step], keys);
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
                nk_attention_scores_e4m3_blackwellrtx_(tile_scores + position_group * 2, query, keys);
            }
        }
    }
}

/** Adds the P · V products of depth quartet @p quartet to @p output over every position group. */
NUMKONG_DEVICE void nk_attention_quartet_values_e4m3_blackwellrtx_(nk_attention_frame_ampere_t const *frame,
                                                                   unsigned groups, unsigned quartet,
                                                                   nk_u32_t const probabilities[4][4],
                                                                   nk_fui32_t output[][4]) {
    unsigned const lane = threadIdx.x & 31;
#pragma unroll nk_attention_position_groups_ampere_k
    for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
        if (position_group >= groups) continue;
        nk_u32_t values[4];
        nk_load_matrices_x4_ampere_(
            nk_shared_address_ampere_(frame->values_shared + (quartet * 32 + lane) * frame->value_stride +
                                      frame->chunk_offset + position_group * 16),
            values);
#pragma unroll 4
        for (unsigned index = 0; index != 4; ++index)
            nk_mma_e4m3_blackwellrtx_(output[quartet * 4 + index], probabilities[0], values[index], 0);
    }
}

/** Adds the P · V products of depth pair @p pair to @p output over every position group. */
NUMKONG_DEVICE void nk_attention_pair_values_e4m3_blackwellrtx_(nk_attention_frame_ampere_t const *frame,
                                                                unsigned groups, unsigned pair,
                                                                nk_u32_t const probabilities[4][4],
                                                                nk_fui32_t output[][4]) {
    unsigned const lane = threadIdx.x & 31;
    unsigned const value_row = pair * 16 + (lane & 7) + (lane >> 4) * 8;
    nk_u32_t values[2][4];
#pragma unroll nk_attention_position_groups_ampere_k / 2
    for (unsigned step = 0; step != nk_attention_position_groups_ampere_k / 2; ++step) {
        if (step >= groups / 2) continue;
        nk_load_matrices_x4_ampere_(nk_shared_address_ampere_(frame->values_shared + value_row * frame->value_stride +
                                                              step * 32 + ((lane >> 3) & 1) * 16),
                                    values[step]);
    }
#pragma unroll nk_attention_position_groups_ampere_k / 2
    for (unsigned step = 0; step != nk_attention_position_groups_ampere_k / 2; ++step) {
        if (step >= groups / 2) continue;
        nk_mma_e4m3_blackwellrtx_(output[pair * 2], probabilities[step], values[step][0], values[step][1]);
        nk_mma_e4m3_blackwellrtx_(output[pair * 2 + 1], probabilities[step], values[step][2], values[step][3]);
    }
}

/**
 *  @brief One E4M3 work item on one block, on native E4M3 MMAs with E4M3 probabilities.
 *  @sa nk_attention_block_bf16_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_block_e4m3_blackwellrtx_(nk_attention_width_t width, nk_attention_mask_t mask,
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
            nk_attention_chunk_scores_e4m3_blackwellrtx_(&frame, groups, queries_in_registers, query_registers,
                                                         query_row, tile_scores);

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
                    nk_attention_weights_e4m3_ada_(four, packed, &row_sum[half]);
                    probabilities[position_group >> 1][(position_group & 1) * 2 + half] = packed[0];
                }
            }
            if (groups == 1) probabilities[0][2] = probabilities[0][3] = 0;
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

        if (groups == 1) {
            // A 16-byte chunk per depth row: half a k32 step.
#pragma unroll nk_attention_tiles_ampere_k / 4
            for (unsigned quartet = 0; quartet != nk_attention_tiles_ampere_k / 4; ++quartet) {
                if (quartet >= max_tiles / 4 || quartet * 4 >= frame.depth_tiles) continue;
                nk_attention_quartet_values_e4m3_blackwellrtx_(&frame, groups, quartet, probabilities, output);
            }
        }
        else {
#pragma unroll nk_attention_tiles_ampere_k / 2
            for (unsigned pair = 0; pair != nk_attention_tiles_ampere_k / 2; ++pair) {
                if (pair >= max_tiles / 2 || pair * 2 >= frame.depth_tiles) continue;
                nk_attention_pair_values_e4m3_blackwellrtx_(&frame, groups, pair, probabilities, output);
            }
        }
    }

    nk_attention_finish_ampere_(split, &frame, max_tiles, output, row_max, row_sum,
                                nk_attention_weight_unit_e4m3_ada_(), arguments->output_scale, shared, arguments, work);
}

/**
 *  @brief Every E4M3 work item of a launch, walked with a stride of the grid, each on the split the
 *      row count of its block calls for.
 *  @sa nk_attention_block_e4m3_blackwellrtx_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_e4m3_blackwellrtx_(nk_attention_width_t width, nk_attention_mask_t mask,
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
            nk_attention_block_e4m3_blackwellrtx_(width, mask, nk_attention_split_positions_k, arguments, &work,
                                                  nk_attention_dynamic_shared_ampere_());
        else
            nk_attention_block_e4m3_blackwellrtx_(width, mask, nk_attention_split_rows_k, arguments, &work,
                                                  nk_attention_dynamic_shared_ampere_());
    }
}

/** The launch for native E4M3 MMAs. */
NUMKONG_INLINE nk_status_t nk_attention_launch_e4m3_blackwellrtx_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, void const *queries,
    void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count,
    nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_size_t query_stride,
    nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_launch_ampere_(
        narrow_kernel, wide_kernel, fallback_kernel, 1, nk_attention_row_bytes_simt_(nk_e4m3_k, depth), 1, queries,
        packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,
        query_stride, output_stride, scale, 1.0f, 1.0f, keys_before, keys_after, tasks_begin, tasks_end, stream);
}

/** Stages the block's NVFP4 query rows as the pack lays out K rows: E2M1 codes, the UE4M3 scales
 *  of their 16-element blocks, then zeros. */
NUMKONG_DEVICE void nk_attention_stage_queries_nvfp4_blackwellrtx_(nk_attention_arguments_t const *arguments,
                                                                   nk_attention_work_t const *work, nk_byte_t *queries,
                                                                   unsigned rows, unsigned row_stride,
                                                                   unsigned row_bytes) {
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

/** Adds one 64-element depth step of Q · Kᵀ to @p tile_scores over every position group, from
 *  this lane's Q fragment and the scales of its A row. */
NUMKONG_DEVICE void nk_attention_step_scores_nvfp4_blackwellrtx_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, unsigned depth, unsigned step, nk_u32_t const query[4],
    nk_u32_t query_scales, nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31;
    unsigned const key_row = frame->chunk_offset + (lane & 7) + (lane >> 4) * 8;
    unsigned const key_column = ((lane >> 3) & 1) * 16, scale_row = frame->chunk_offset + (lane >> 2);
#pragma unroll nk_attention_position_groups_ampere_k
    for (unsigned position_group = 0; position_group != nk_attention_position_groups_ampere_k; ++position_group) {
        if (position_group >= groups) continue;
        nk_u32_t keys[4];
        nk_load_matrices_x4_ampere_(
            nk_shared_address_ampere_(frame->keys_shared + (key_row + position_group * 16) * frame->row_stride +
                                      step * 32 + key_column),
            keys);
        nk_byte_t const *scales = frame->keys_shared + (scale_row + position_group * 16) * frame->row_stride;
        nk_mma_nvfp4_blackwellrtx_(tile_scores[position_group * 2], query, keys[0], keys[1], query_scales,
                                   nk_attention_step_scales_nvfp4_blackwellrtx_(scales, depth, step));
        nk_mma_nvfp4_blackwellrtx_(
            tile_scores[position_group * 2 + 1], query, keys[2], keys[3], query_scales,
            nk_attention_step_scales_nvfp4_blackwellrtx_(scales + 8 * frame->row_stride, depth, step));
    }
}

/** Scores this warp's rows against the chunk's position groups into @p tile_scores, taking Q
 *  from @p query_registers when @p queries_in_registers and from shared memory otherwise, scaled
 *  by the tensor scales and the softmax scale as a mantissa product and a power of two. */
NUMKONG_DEVICE void nk_attention_chunk_scores_nvfp4_blackwellrtx_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, unsigned depth, int queries_in_registers,
    nk_u32_t const query_registers[nk_attention_query_steps_nvfp4_blackwellrtx_k][4],
    nk_u32_t const query_scale_registers[nk_attention_query_steps_nvfp4_blackwellrtx_k], unsigned query_row,
    nk_byte_t const *query_scales_row, nk_f32_t score_multiplier, nk_i32_t score_exponent,
    nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4]) {
    unsigned const lane = threadIdx.x & 31, steps = (unsigned)nk_size_divide_round_up_(depth, 64);
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) tile_scores[tile][element].u = 0;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_nvfp4_blackwellrtx_k
        for (unsigned step = 0; step != nk_attention_query_steps_nvfp4_blackwellrtx_k; ++step)
            if (step < steps)
                nk_attention_step_scores_nvfp4_blackwellrtx_(frame, groups, depth, step, query_registers[step],
                                                             query_scale_registers[step], tile_scores);
    }
    else {
        for (unsigned step = 0; step < steps; ++step) {
            nk_u32_t query[4];
            nk_load_matrices_x4_ampere_(
                nk_shared_address_ampere_(frame->queries_shared + query_row * frame->row_stride + step * 32 +
                                          (lane >> 4) * 16),
                query);
            nk_attention_step_scores_nvfp4_blackwellrtx_(
                frame, groups, depth, step, query,
                nk_attention_step_scales_nvfp4_blackwellrtx_(query_scales_row, depth, step), tile_scores);
        }
    }
#pragma unroll 2 * nk_attention_position_groups_ampere_k
    for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            tile_scores[tile][element].f = nk_f32_scale_simt_(tile_scores[tile][element].f * score_multiplier,
                                                              score_exponent);
}

/** Moves this warp's probabilities so lane q of a quad holds positions 8 · q to 8 · q + 7 of each
 *  32 of both its rows in @p weights, as the E2M1 A fragment's bytes take them, from the score
 *  columns 2 · q and 2 · q + 1 of every tile that each lane holds. */
NUMKONG_DEVICE void nk_attention_transpose_weights_nvfp4_blackwellrtx_(
    nk_fui32_t const tile_scores[2 * nk_attention_position_groups_ampere_k][4], nk_f32_t weights[2][2][8]) {
    unsigned const quad = threadIdx.x & 3;
#pragma unroll 8
    for (unsigned index = 0; index != 8; ++index) {
        unsigned const tiles = index >> 2, half = (index >> 1) & 1, column = index & 1;
        nk_f32_t const first = tile_scores[tiles * 4][half * 2 + column].f;
        nk_f32_t const second = tile_scores[tiles * 4 + 1][half * 2 + column].f;
        nk_f32_t const third = tile_scores[tiles * 4 + 2][half * 2 + column].f;
        nk_f32_t const fourth = tile_scores[tiles * 4 + 3][half * 2 + column].f;
        // Round d swaps with lane quad ^ d the column of the tile each needs from the other.
#pragma unroll 4
        for (unsigned distance = 0; distance != 4; ++distance) {
            unsigned const partner = quad ^ distance;
            nk_f32_t const sent = partner == 0 ? first : partner == 1 ? second : partner == 2 ? third : fourth;
            nk_f32_t const received = distance ? __shfl_xor_sync(0xFFFFFFFFu, sent, distance) : sent;
            if (partner == 0) weights[half][tiles][column] = received;
            if (partner == 1) weights[half][tiles][2 + column] = received;
            if (partner == 2) weights[half][tiles][4 + column] = received;
            if (partner == 3) weights[half][tiles][6 + column] = received;
        }
    }
}

/**
 *  @brief Adds P · V of 16-element depth block @p block to its two output tiles.
 *
 *  Each probability takes its position's V scale of the block. Lanes 0 and 1 of a quad hold one
 *  16-position block of the reduction, lanes 2 and 3 the next, for positions 0 to 31 and 32 to 63.
 *  Each block scales by the power of two putting its largest in [128, 256) and rounds to E2M1
 *  under the UE4M3 scale reaching that, alone in its MMA, whose partial the F32 accumulation takes
 *  back times the inverse power, so blocks far apart in one row keep their codes. V's codes go in
 *  at unit scale, lane q gathering bytes q mod 2 + 2 · j of the 8 from byte 8 · ⌊q/2⌋ of each 16.
 */
NUMKONG_DEVICE void nk_attention_block_values_nvfp4_blackwellrtx_(nk_attention_frame_ampere_t const *frame,
                                                                  unsigned groups, unsigned block, unsigned blocks,
                                                                  unsigned value_stride, nk_byte_t const *value_scales,
                                                                  nk_f32_t const weights[2][2][8],
                                                                  nk_fui32_t output[][4]) {
    unsigned const lane = threadIdx.x & 31, group = lane >> 2, quad = lane & 3;
    nk_f32_t folded[2][2][8];
    nk_f32_t maxima[2][2] = {{0, 0}, {0, 0}};
#pragma unroll 2
    for (unsigned tiles = 0; tiles != 2; ++tiles)
#pragma unroll 4
        for (unsigned pair = 0; pair != 4; ++pair) {
            unsigned const position = frame->chunk_offset + tiles * 32 + quad * 8 + pair * 2;
            nk_f32_t scales[2] = {0, 0};
            if (tiles * 32 + quad * 8 < groups * nk_attention_group_ampere_k) {
                nk_u32_t const halves = nk_e4m3x2_to_f16x2_ada_(
                    (unsigned short)((value_scales[position * blocks + block] & 0x7Fu) |
                                     ((value_scales[(position + 1) * blocks + block] & 0x7Fu) << 8)));
                scales[0] = __half2float(__ushort_as_half((unsigned short)(halves & 0xFFFFu)));
                scales[1] = __half2float(__ushort_as_half((unsigned short)(halves >> 16)));
            }
#pragma unroll 4
            for (unsigned index = 0; index != 4; ++index) {
                unsigned const half = index >> 1, column = index & 1;
                folded[half][tiles][pair * 2 + column] = weights[half][tiles][pair * 2 + column] * scales[column];
                maxima[half][tiles] = fmaxf(maxima[half][tiles], folded[half][tiles][pair * 2 + column]);
            }
        }
    // Index half · 2 + tiles holds reduction block 2 · tiles + ⌊quad/2⌋ of that row half.
    nk_i32_t powers[4];
    nk_f32_t normalizers[4], inverses[4];
    nk_u32_t codes[4];
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index) {
        unsigned const half = index >> 1, tiles = index & 1;
        nk_f32_t const largest = fmaxf(maxima[half][tiles], __shfl_xor_sync(0xFFFFFFFFu, maxima[half][tiles], 1));
        nk_i32_t exponent;
        nk_f32_split_simt_(largest, &exponent);
        // From 2⁻¹¹⁹ down the power stops at 2¹²⁶, keeping both factors normal F32.
        powers[index] = 7 - (exponent < -119 ? -119 : exponent);
        normalizers[index] = __uint_as_float((nk_u32_t)(127 + powers[index]) << 23);
        codes[index] = nk_ue4m3_ceiling_blackwellrtx_(largest * normalizers[index] / 6.0f, &inverses[index]);
    }
    // The scales of A row group + 8 · (quad & 1), the MMA operand this lane supplies, and the
    // inverse powers of all four reduction blocks of both rows.
    nk_u32_t row_scales = 0;
    nk_f32_t restorers[2][4];
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index) {
        unsigned const half = index >> 1, tiles = index & 1, own = tiles * 2 + (quad >> 1);
        nk_u32_t const other_code = __shfl_xor_sync(0xFFFFFFFFu, quad & 1 ? codes[2 + tiles] : codes[tiles], 2);
        nk_i32_t const other_power = __shfl_xor_sync(0xFFFFFFFFu, powers[index], 2);
        if (half == (quad & 1)) row_scales |= (codes[index] << (8 * own)) | (other_code << (8 * (own ^ 1)));
#pragma unroll 2
        for (unsigned side = 0; side != 2; ++side)
            restorers[half][tiles * 2 + side] = __uint_as_float(
                (nk_u32_t)(127 - (side == (quad >> 1) ? powers[index] : other_power)) << 23);
    }
    nk_u32_t a_fragment[4];
#pragma unroll 4
    for (unsigned index = 0; index != 4; ++index) {
        unsigned const half = index & 1, tiles = index >> 1;
        nk_f32_t quantized[8];
#pragma unroll 8
        for (unsigned value = 0; value != 8; ++value)
            quantized[value] = folded[half][tiles][value] * normalizers[half * 2 + tiles] * inverses[half * 2 + tiles];
        a_fragment[index] = nk_f32x8_to_e2m1x8_blackwellrtx_(quantized);
    }
    // Bytes q mod 2, 2 + q mod 2, 4 + q mod 2 and 6 + q mod 2 of the 8 loaded.
    unsigned const selector = quad & 1 ? 0x7531u : 0x6420u;
#pragma unroll 2
    for (unsigned column_tile = 0; column_tile != 2; ++column_tile) {
        unsigned const tile = block * 2 + column_tile;
        uint2 const *codes_row = (uint2 const *)(frame->values_shared + (tile * 8 + group) * value_stride +
                                                 frame->chunk_offset / 2 + (quad >> 1) * 8);
        uint2 const low = codes_row[0], high = groups > 2 ? codes_row[2] : make_uint2(0, 0);
        nk_u32_t const first = __byte_perm(low.x, low.y, selector), second = __byte_perm(high.x, high.y, selector);
#pragma unroll 4
        for (unsigned reduction_block = 0; reduction_block != 4; ++reduction_block) {
            if (reduction_block >= groups) continue;
            // UE4M3 0x38 is 1.0, as V's own scales are already in the weights.
            nk_fui32_t partial[4] = {{0}, {0}, {0}, {0}};
            nk_mma_nvfp4_blackwellrtx_(partial, a_fragment, first, second,
                                       row_scales & (0xFFu << (8 * reduction_block)), 0x38383838u);
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                output[tile][element].f = fmaf(partial[element].f, restorers[element >> 1][reduction_block],
                                               output[tile][element].f);
        }
    }
}

/**
 *  @brief One NVFP4 work item on one block, on block-scaled MMAs for both products.
 *  @sa nk_attention_block_bf16_ampere_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_block_nvfp4_blackwellrtx_(nk_attention_width_t width, nk_attention_mask_t mask,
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
    // V rows hold half a byte per position, and the panel's V scales follow them.
    unsigned const value_stride = frame.panel / 2 + nk_attention_row_padding_ampere_k;
    nk_byte_t *value_scales = frame.values_shared + depth * value_stride;
    nk_byte_t const *value_scales_plane = frame.values_plane + depth * (frame.positions_padded / 2);
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)arguments->packed;
    nk_i32_t query_exponent, key_exponent;
    nk_f32_t const query_mantissa = nk_f32_split_simt_(
        arguments->query_tensor_scale ? *arguments->query_tensor_scale : 1.0f, &query_exponent);
    nk_f32_t const score_multiplier = arguments->scale2 * query_mantissa *
                                      nk_f32_split_simt_(header->key_tensor_scale, &key_exponent);
    nk_i32_t const score_exponent = query_exponent + key_exponent;
    // Retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    if (frame.panel_first < frame.panel_end)
        nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, (nk_size_t)frame.panel_first * frame.panel,
                                        frame.panel, frame.row_bytes);
    nk_commit_async_ampere_();

    nk_attention_stage_queries_nvfp4_blackwellrtx_(arguments, work, frame.queries_shared, frame.block_rows,
                                                   frame.row_stride, frame.row_bytes);
    __syncthreads();

    nk_u32_t query_registers[nk_attention_query_steps_nvfp4_blackwellrtx_k][4];
    nk_u32_t query_scale_registers[nk_attention_query_steps_nvfp4_blackwellrtx_k];
    unsigned const query_row = frame.warp_row_base + (lane & 7) + ((lane >> 3) & 1) * 8;
    nk_byte_t const *query_scales_row = frame.queries_shared +
                                        (frame.warp_row_base + (lane >> 2) + (lane & 1) * 8) * frame.row_stride;
    int const queries_in_registers = width == nk_attention_width_128_k;
    if (queries_in_registers) {
#pragma unroll nk_attention_query_steps_nvfp4_blackwellrtx_k
        for (unsigned step = 0; step != nk_attention_query_steps_nvfp4_blackwellrtx_k; ++step)
            if (step < steps) {
                nk_load_matrices_x4_ampere_(
                    nk_shared_address_ampere_(frame.queries_shared + query_row * frame.row_stride + step * 32 +
                                              (lane >> 4) * 16),
                    query_registers[step]);
                query_scale_registers[step] = nk_attention_step_scales_nvfp4_blackwellrtx_(query_scales_row, depth,
                                                                                           step);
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

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_wait_async_ampere_(0);
        // K has landed, and every warp is done with the V buffer this refills.
        __syncthreads();
        nk_size_t const panel_position = (nk_size_t)panel_index * frame.panel;
        nk_attention_stage_columns_ampere_(frame.values_shared, frame.values_plane, frame.positions_padded / 2,
                                           panel_position / 2, frame.panel / 2, depth);
        nk_attention_stage_rows_ampere_(value_scales, value_scales_plane + panel_position * blocks, 0, 1,
                                        frame.panel * blocks);
        nk_commit_async_ampere_();

        unsigned const chunk_begin = (unsigned)panel_position + frame.chunk_offset;
        nk_diagonal_band_coverage_t const coverage = nk_attention_tile_coverage_simt_(
            frame.band, frame.warp_first, frame.warp_rows, chunk_begin, groups * nk_attention_group_ampere_k,
            frame.length);
        int const active = coverage != nk_diagonal_band_outside_k;
        nk_fui32_t tile_scores[2 * nk_attention_position_groups_ampere_k][4];
        nk_f32_t weights[2][2][8];
        if (active) {
            nk_attention_chunk_scores_nvfp4_blackwellrtx_(&frame, groups, depth, queries_in_registers, query_registers,
                                                          query_scale_registers, query_row, query_scales_row,
                                                          score_multiplier, score_exponent, tile_scores);
            nk_f32_t correction[2] = {1.0f, 1.0f};
            nk_attention_softmax_ampere_(nk_cross_epilogue_f32_k, tile_scores, &frame, groups, work, 1.0f, coverage,
                                         chunk_begin, row_max, row_sum, correction);
#pragma unroll 2 * nk_attention_position_groups_ampere_k
            for (unsigned tile = 0; tile != 2 * nk_attention_position_groups_ampere_k; ++tile) {
                if (tile >= 2 * groups) continue;
                row_sum[0] += tile_scores[tile][0].f + tile_scores[tile][1].f;
                row_sum[1] += tile_scores[tile][2].f + tile_scores[tile][3].f;
            }
            nk_attention_rescale_ampere_(output, max_tiles, frame.depth_tiles, correction);
            nk_attention_transpose_weights_nvfp4_blackwellrtx_(tile_scores, weights);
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
        for (unsigned block = 0; block != nk_attention_tiles_ampere_k / 2; ++block) {
            if (block >= blocks || block * 2 >= max_tiles) continue;
            nk_attention_block_values_nvfp4_blackwellrtx_(&frame, groups, block, blocks, value_stride, value_scales,
                                                          weights, output);
        }
    }

    nk_attention_finish_ampere_(split, &frame, max_tiles, output, row_max, row_sum, 1.0f, header->value_tensor_scale,
                                shared, arguments, work);
}

/**
 *  @brief Every NVFP4 work item of a launch, walked with a stride of the grid, each on the split
 *      the row count of its block calls for.
 *  @sa nk_attention_block_nvfp4_blackwellrtx_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_nvfp4_blackwellrtx_(nk_attention_width_t width, nk_attention_mask_t mask,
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
            nk_attention_block_nvfp4_blackwellrtx_(width, mask, nk_attention_split_positions_k, arguments, &work,
                                                   nk_attention_dynamic_shared_ampere_());
        else
            nk_attention_block_nvfp4_blackwellrtx_(width, mask, nk_attention_split_rows_k, arguments, &work,
                                                   nk_attention_dynamic_shared_ampere_());
    }
}

/** The launch for NVFP4, the Ampere launch with the query scales the kernels read. */
NUMKONG_INLINE nk_status_t nk_attention_launch_nvfp4_blackwellrtx_(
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
        return nk_launch_resident_cuda_(fallback_kernel, nk_attention_threads_k, 0, 0, NUMKONG_SIZE_MAX, &arguments,
                                        stream);
    nk_attention_width_t const width = depth <= nk_attention_narrow_depth_ampere_k ? nk_attention_width_128_k
                                                                                   : nk_attention_width_256_k;
    nk_size_t const shared_bytes = nk_attention_shared_layout_ampere_(
        1, nk_attention_row_bytes_simt_(nk_nvfp4_k, depth), 1, width, depth, &arguments);
    return nk_launch_resident_cuda_(
        width == nk_attention_width_128_k ? narrow_kernel : wide_kernel, nk_attention_threads_k, shared_bytes,
        nk_attention_shared_ceiling_ampere_(1, 1, width), NUMKONG_SIZE_MAX, &arguments, stream);
}

#pragma endregion Tile

#pragma region Attention Macros

/**
 *  @brief Generates the narrow and wide kernels of one block-scaled dtype, unmasked and masked by
 *      the band, and the fallback kernel, then the public attention entry point over them, taking
 *      the queries with their scales.
 *  @sa nk_define_attention_packed_simt_ for the kernels and the pack the entry point trusts.
 */
#define nk_define_attention_packed_blackwellrtx_(input_type)                                                          \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_narrow_blackwellrtx_kernel_(nk_attention_arguments_t arguments) {          \
        nk_attention_tile_##input_type##_blackwellrtx_(nk_attention_width_128_k, nk_attention_mask_none_k,            \
                                                       &arguments);                                                   \
    }                                                                                                                 \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_wide_blackwellrtx_kernel_(nk_attention_arguments_t arguments) {            \
        nk_attention_tile_##input_type##_blackwellrtx_(nk_attention_width_256_k, nk_attention_mask_none_k,            \
                                                       &arguments);                                                   \
    }                                                                                                                 \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_narrow_masked_blackwellrtx_kernel_(nk_attention_arguments_t arguments) {   \
        nk_attention_tile_##input_type##_blackwellrtx_(nk_attention_width_128_k, nk_attention_mask_diagonal_band_k,   \
                                                       &arguments);                                                   \
    }                                                                                                                 \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_wide_masked_blackwellrtx_kernel_(nk_attention_arguments_t arguments) {     \
        nk_attention_tile_##input_type##_blackwellrtx_(nk_attention_width_256_k, nk_attention_mask_diagonal_band_k,   \
                                                       &arguments);                                                   \
    }                                                                                                                 \
    static __global__ void __launch_bounds__(nk_attention_threads_k, 1)                                               \
        nk_attention_packed_##input_type##_fallback_blackwellrtx_kernel_(nk_attention_arguments_t arguments) {        \
        nk_attention_fallback_##input_type##_cuda_(&arguments);                                                       \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_attention_packed_workspace_##input_type##_blackwellrtx(                                \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,           \
        nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {                 \
        nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),   \
            nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);                                      \
        workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;                   \
        return nk_success_k;                                                                                          \
    }                                                                                                                 \
    NUMKONG_API nk_status_t nk_attention_packed_##input_type##_blackwellrtx(                                          \
        nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,         \
        nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,                     \
        nk_cross_##input_type##_operand_t const *queries, nk_size_t query_stride, void const *key_value_packed,       \
        nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, \
        void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {                                             \
        nk_unused_(workspace), nk_unused_(workspace_bytes);                                                           \
        if (!nk_cross_whole_blocks_serial_(nk_##input_type##_k, depth)) return nk_unexpected_dimensions_k;            \
        nk_cross_operand_t const query = nk_cross_operand_serial_(nk_##input_type##_k, queries, query_stride);        \
        nk_status_t const reached = nk_attention_accessible_cuda_(                                                    \
            head_count, depth, query_offsets, query_token_count, &query, query_stride,                                \
            nk_attention_codes_bytes_simt_(nk_##input_type##_k, head_count * depth),                                  \
            nk_cross_scale_blocks_serial_(nk_##input_type##_k, head_count * depth), key_value_packed, output,         \
            output_stride, log_sum_exp, stream);                                                                      \
        if (reached != nk_success_k) return reached;                                                                  \
        int const masked = keys_before != NUMKONG_SIZE_MAX || keys_after != NUMKONG_SIZE_MAX;                         \
        return nk_attention_launch_##input_type##_blackwellrtx_(                                                      \
            masked ? (void const *)nk_attention_packed_##input_type##_narrow_masked_blackwellrtx_kernel_              \
                   : (void const *)nk_attention_packed_##input_type##_narrow_blackwellrtx_kernel_,                    \
            masked ? (void const *)nk_attention_packed_##input_type##_wide_masked_blackwellrtx_kernel_                \
                   : (void const *)nk_attention_packed_##input_type##_wide_blackwellrtx_kernel_,                      \
            (void const *)nk_attention_packed_##input_type##_fallback_blackwellrtx_kernel_, &query, key_value_packed, \
            output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,           \
            query_stride, output_stride, scale, keys_before, keys_after, tasks_begin, tasks_end, stream);             \
    }

#pragma endregion Attention Macros

#if NUMKONG_TARGET_BLACKWELLRTX
#if NUMKONG_FAMILY_ATTENTION

/** @ref nk_attention_pack_directory_cuda_ as the Blackwell RTX tier's own kernel, for its packs. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_pack_directory_blackwellrtx_kernel_(unsigned char *packed, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *key_offsets,
                                                     nk_u32_t const *key_lengths, nk_size_t segment_count,
                                                     nk_size_t row_bytes, nk_size_t directory_bytes,
                                                     nk_capability_t capability) {
    nk_attention_pack_directory_cuda_(packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                      row_bytes, directory_bytes, capability);
}

#pragma region Instantiations

#if NUMKONG_DTYPE_E4M3
nk_define_attention_pack_size_simt_(e4m3, blackwellrtx)
nk_define_attention_packed_shape_cuda_(e4m3, blackwellrtx)
nk_define_attention_pack_cuda_(e4m3, blackwellrtx, e4m3)
nk_define_attention_append_cuda_(e4m3, blackwellrtx, e4m3)
nk_define_attention_packed_simt_(e4m3, blackwellrtx, cuda)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_attention_pack_size_simt_(nvfp4, blackwellrtx)
nk_define_attention_packed_shape_cuda_(nvfp4, blackwellrtx)
nk_define_attention_pack_cuda_(nvfp4, blackwellrtx, nvfp4)
nk_define_attention_append_cuda_(nvfp4, blackwellrtx, nvfp4)
nk_define_attention_packed_blackwellrtx_(nvfp4)
#endif

#pragma endregion Instantiations
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_BLACKWELLRTX

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_BLACKWELLRTX_
#endif // NUMKONG_ARCH_CUDA_
#endif // NUMKONG_ATTENTION_BLACKWELLRTX_CUH
