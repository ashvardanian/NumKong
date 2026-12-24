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
 *  NVFP4 takes <tt>mma.m16n8k64.kind::mxf4nvf4</tt> for S, accumulating in F32. S reads the UE4M3 block
 *  scales of Q and K as they are, and the tensor scales enter the scores as an F32 mantissa product
 *  and 3 powers of two. V's block scales run along depth, across the positions P · V reduces over,
 *  so no block-scaled MMA takes them: V decodes to F16, where every E2M1 code times its UE4M3 scale
 *  is exact, once per panel on the rows split and in each warp's registers on the positions split.
 *  P · V then runs on F16 MMAs with F16 probabilities, and the output takes the V tensor scale.
 */
#ifndef NUMKONG_ATTENTION_BLACKWELLRTX_CUH
#define NUMKONG_ATTENTION_BLACKWELLRTX_CUH

#if NUMKONG_ARCH_CUDA_
#if NUMKONG_ARCH_CUDA_BLACKWELLRTX_

#include "numkong/attention/ampere.cuh" // `nk_attention_frame_ampere_t`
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

/** Widens the 4 E2M1 pairs of @p codes into 4 F16 pairs, each low nibble into the low half. */
NUMKONG_DEVICE void nk_e2m1x8_to_f16x8_blackwellrtx_(nk_u32_t codes, nk_u32_t halves[4]) {
    asm("{\n"                                         //
        ".reg .b8 byte0, byte1, byte2, byte3;\n"      //
        "mov.b32 {byte0, byte1, byte2, byte3}, %4;\n" //
        "cvt.rn.f16x2.e2m1x2 %0, byte0;\n"            //
        "cvt.rn.f16x2.e2m1x2 %1, byte1;\n"            //
        "cvt.rn.f16x2.e2m1x2 %2, byte2;\n"            //
        "cvt.rn.f16x2.e2m1x2 %3, byte3;\n"            //
        "}\n"
        : "=r"(halves[0]), "=r"(halves[1]), "=r"(halves[2]), "=r"(halves[3])
        : "r"(codes));
}

/** Widens the 2 E2M1 pairs of @p codes into 2 F16 pairs, each low nibble into the low half. */
NUMKONG_DEVICE void nk_e2m1x4_to_f16x4_blackwellrtx_(unsigned short codes, nk_u32_t halves[2]) {
    asm("{\n"                              //
        ".reg .b8 byte0, byte1;\n"         //
        "mov.b16 {byte0, byte1}, %2;\n"    //
        "cvt.rn.f16x2.e2m1x2 %0, byte0;\n" //
        "cvt.rn.f16x2.e2m1x2 %1, byte1;\n" //
        "}\n"
        : "=r"(halves[0]), "=r"(halves[1])
        : "h"(codes));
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
            nk_shared_address_ampere_(frame->values_shared +
                                      nk_swizzled_offset_xor_line_simt_(quartet * 32 + lane,
                                                                        frame->chunk_offset + position_group * 16,
                                                                        frame->value_stride)),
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
        nk_load_matrices_x4_ampere_(
            nk_shared_address_ampere_(
                frame->values_shared +
                nk_swizzled_offset_xor_line_simt_(value_row, step * 32 + ((lane >> 3) & 1) * 16, frame->value_stride)),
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
 *  by the tensor scales and the softmax scale as a mantissa product and 3 powers of two. */
NUMKONG_DEVICE void nk_attention_chunk_scores_nvfp4_blackwellrtx_(
    nk_attention_frame_ampere_t const *frame, unsigned groups, unsigned depth, int queries_in_registers,
    nk_u32_t const query_registers[nk_attention_query_steps_nvfp4_blackwellrtx_k][4],
    nk_u32_t const query_scale_registers[nk_attention_query_steps_nvfp4_blackwellrtx_k], unsigned query_row,
    nk_byte_t const *query_scales_row, nk_f32_t score_multiplier, nk_f32_t const score_powers[3],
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
            tile_scores[tile][element].f = nk_f32_scale_powers_simt_(tile_scores[tile][element].f * score_multiplier,
                                                                     score_powers);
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
NUMKONG_DEVICE int nk_attention_decode_values_nvfp4_blackwellrtx_(nk_byte_t const *codes, unsigned value_stride,
                                                                  nk_byte_t const *value_scales, unsigned depth,
                                                                  unsigned panel, nk_byte_t *decoded) {
    unsigned const blocks = depth / 16, position_groups = panel / 16, units = blocks * position_groups * 4;
    int nans = 0;
    for (unsigned unit = threadIdx.x; unit < units; unit += nk_attention_threads_k) {
        unsigned const quarter = unit & 3, block = (unit >> 2) % blocks, position_group = (unit >> 2) / blocks;
        unsigned const rotation = nk_attention_decoded_rows_rotation_simt_(unit);
        nk_byte_t const *scales = value_scales + position_group * 16 * blocks + block;
        nk_u32_t scale_pairs[8];
#pragma unroll 8
        for (unsigned pair = 0; pair != 8; ++pair) {
            nk_u32_t const scale_codes = scales[pair * 2 * blocks] | ((nk_u32_t)scales[(pair * 2 + 1) * blocks] << 8);
            nk_u32_t const finite = nk_ue4m3x4_nans_to_zeros_ampere_(scale_codes);
            nans |= finite != (scale_codes & 0x7F7Fu);
            scale_pairs[pair] = nk_e4m3x2_to_f16x2_ada_((unsigned short)finite);
        }
#pragma unroll 4
        for (unsigned row = 0; row != 4; ++row) {
            unsigned const element = block * 16 + quarter * 4 + ((row + rotation) & 3);
            uint2 const packed = *(
                uint2 const *)(codes + nk_swizzled_offset_xor_line_simt_(element, position_group * 8, value_stride));
            nk_u32_t low[4], high[4];
            nk_e2m1x8_to_f16x8_blackwellrtx_(packed.x, low);
            nk_e2m1x8_to_f16x8_blackwellrtx_(packed.y, high);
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

/**
 *  @brief Decodes NVFP4 V at 16 positions and 16 depth columns into the exact F16 B fragments of
 *      two @c m16n8k16 MMAs, ordered as @c ldmatrix.x4 reads them from a decoded panel.
 *  @param[in] codes The 8 code bytes of the 16 positions at the first depth column, slots ordered
 *      as @c nk_attention_slot_simt_ fills them, so byte 2q holds positions 2q and 2q + 1 and byte
 *      2q + 1 holds positions 2q + 8 and 2q + 9.
 *  @param[in] code_stride Bytes of a staged row, which is also the width of its shared swizzle.
 *  @param[in] first_byte Byte of the 16 positions' codes within each row.
 *  @param[in] scales The UE4M3 scale of the first position for the columns' 16-element block.
 *  @param[in] scale_stride Bytes from one position's scale to the next.
 */
NUMKONG_DEVICE void nk_attention_fragment_values_nvfp4_blackwellrtx_(nk_byte_t const *codes, unsigned code_stride,
                                                                     unsigned first_byte, nk_byte_t const *scales,
                                                                     unsigned scale_stride, nk_u32_t values[4]) {
    unsigned const lane = threadIdx.x & 31, group = lane >> 2, quad = lane & 3;
    nk_byte_t const *quad_scales = scales + quad * 2 * scale_stride;
    nk_u32_t const low_scales = nk_e4m3x2_to_f16x2_ada_(
        (unsigned short)nk_ue4m3x4_nans_to_zeros_ampere_(quad_scales[0] | ((nk_u32_t)quad_scales[scale_stride] << 8)));
    nk_u32_t const high_scales = nk_e4m3x2_to_f16x2_ada_((unsigned short)nk_ue4m3x4_nans_to_zeros_ampere_(
        quad_scales[8 * scale_stride] | ((nk_u32_t)quad_scales[9 * scale_stride] << 8)));
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile) {
        nk_u32_t halves[2];
        nk_e2m1x4_to_f16x4_blackwellrtx_(
            *(unsigned short const *)(codes + nk_swizzled_offset_xor_line_simt_(tile * 8 + group, first_byte + quad * 2,
                                                                                code_stride)),
            halves);
        values[tile * 2] = nk_f16x2_multiply_ampere_(halves[0], low_scales);
        values[tile * 2 + 1] = nk_f16x2_multiply_ampere_(halves[1], high_scales);
    }
}

/** Adds P · V of this warp's 16 positions to @p output on F16 MMAs, decoding the staged NVFP4 V
 *  panel in registers. */
NUMKONG_DEVICE void nk_attention_warp_values_nvfp4_blackwellrtx_(
    nk_attention_frame_ampere_t const *frame, unsigned depth, unsigned max_tiles, nk_byte_t const *values,
    unsigned value_stride, nk_byte_t const *value_scales, nk_u32_t const probabilities[4], nk_fui32_t output[][4]) {
    unsigned const blocks = depth / 16;
#pragma unroll nk_attention_tiles_ampere_k / 2
    for (unsigned pair = 0; pair != nk_attention_tiles_ampere_k / 2; ++pair) {
        if (pair >= max_tiles / 2 || pair >= blocks) continue;
        nk_u32_t fragment[4];
        nk_attention_fragment_values_nvfp4_blackwellrtx_(
            values + pair * 16 * value_stride, value_stride, frame->chunk_offset / 2,
            value_scales + frame->chunk_offset * blocks + pair, blocks, fragment);
        nk_mma_f16_ampere_(output[pair * 2], probabilities, fragment[0], fragment[1]);
        nk_mma_f16_ampere_(output[pair * 2 + 1], probabilities, fragment[2], fragment[3]);
    }
}

/**
 *  @brief One NVFP4 work item on one block, on block-scaled MMAs for the scores and F16 MMAs over
 *      the V panel decoded exactly for P · V.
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
    // V rows hold half a byte per position, and the panel's V scales follow them; the positions
    // split decodes V in registers from two such panels in turn, the rows split into one F16 panel.
    int const positions = split == nk_attention_split_positions_k;
    unsigned const value_stride = frame.panel / 2;
    unsigned const values_bytes = (unsigned)nk_attention_values_bytes_nvfp4_ampere_(depth, frame.panel);
    nk_byte_t const *value_scales_plane = frame.values_plane + depth * (frame.positions_padded / 2);
    nk_byte_t *decoded = shared + nk_dynamic_shared_bytes_ampere_() - depth * frame.panel * 2;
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
        int value_nans = positions;
        if (!positions)
            value_nans = nk_attention_decode_values_nvfp4_blackwellrtx_(values, value_stride, value_scales, depth,
                                                                        frame.panel, decoded);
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
            nk_attention_chunk_scores_nvfp4_blackwellrtx_(&frame, groups, depth, queries_in_registers, query_registers,
                                                          query_scale_registers, query_row, query_scales_row,
                                                          score_multiplier, score_powers, tile_scores);
            nk_f32_t correction[2] = {1.0f, 1.0f};
            nk_attention_softmax_ampere_(nk_cross_epilogue_f32_k, tile_scores, &frame, groups, work, 1.0f, coverage,
                                         chunk_begin, row_max, row_sum, correction);
            nk_attention_pack_weights_f16_ampere_(tile_scores, groups, row_sum, probabilities);
            nk_attention_rescale_ampere_(output, max_tiles, frame.depth_tiles, correction);
        }

        // The decoded panel is whole, and every warp is done with the K and V buffers these refill.
        value_nans = __syncthreads_or(value_nans);
        if (panel_index + 1 < frame.panel_end) {
            nk_attention_stage_rows_ampere_(frame.keys_shared, frame.keys_plane, next_position, frame.panel,
                                            frame.row_bytes);
            if (!positions) {
                nk_attention_stage_columns_ampere_(values, frame.values_plane, frame.positions_padded / 2,
                                                   next_position / 2, frame.panel / 2, depth);
                nk_attention_stage_rows_ampere_(value_scales, value_scales_plane + next_position * blocks, 0, 1,
                                                frame.panel * blocks);
            }
        }
        nk_commit_async_ampere_();
        if (!active) continue;
        if (positions)
            nk_attention_warp_values_nvfp4_blackwellrtx_(&frame, depth, max_tiles, values, value_stride, value_scales,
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

#pragma endregion Tile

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
nk_define_attention_packed_scaled_simt_(nvfp4, blackwellrtx, cuda, nk_attention_launch_nvfp4_ampere_)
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
