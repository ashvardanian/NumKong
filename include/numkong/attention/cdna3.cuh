/**
 *  @file include/numkong/attention/cdna3.cuh
 *  @author Ash Vardanian
 *  @date October 7, 2026
 *  @brief Ragged attention for AMD Instinct MI300, gfx942.
 *
 *  @sa c/numkong/attention.h
 *  @sa include/numkong/dots/cdna3.cuh
 *
 *  FlashAttention-2 on 16 × 16 MFMAs: two wavefronts own the 64 rows of a work item, 32 each as two
 *  16-row query tiles, and walk 64-position K and V panels staged in shared memory with a base-2
 *  online softmax per row. Scores come out transposed, Sᵀ = K · Qᵀ, so each lane holds 4 positions
 *  of one query row, exactly the probabilities its lane feeds P · V as the A operand; K rows are
 *  picked per lane so those positions are the ones the V operand holds. BF16 multiplies BF16, and
 *  I8 runs exact integer MFMA with U8 probabilities offset into I8, each 64-byte depth step and each
 *  P · V step taking two of MI300's MFMAs. MI300's Float8 MFMA reads the FNUZ encodings rather than
 *  OCP's, so E4M3 runs the @c rocm kernel. MI300 has no FP4 MFMA either, so NVFP4 widens Q, K and V
 *  to F16 as it stages them, exactly, since F16 holds every E2M1 code times its UE4M3 scale, and
 *  runs the F16 MFMA with F16 weights, the tensor scales entering the scores as an F32 mantissa
 *  product and 3 powers of two and the output as V's. Depths above 256 fall back to the @c rocm
 *  kernel, and so do BF16 depths above 128 and NVFP4 ones whose panels outgrow MI300's 64 KiB of
 *  LDS. The pack layout and the work scheduler are the @c rocm capability's; the staging, the frame
 *  helpers and the launches serve the CDNA4 kernel too, and the staging and the launches the CDNA5
 *  kernel as well.
 */
#ifndef NUMKONG_ATTENTION_CDNA3_CUH
#define NUMKONG_ATTENTION_CDNA3_CUH

#if NUMKONG_ARCH_ROCM_
#if NUMKONG_ARCH_ROCM_CDNA3_

#include "numkong/attention/rocm.cuh" // `nk_attention_schedule_next_rocm_`, `nk_attention_fallback_bf16_rocm_`
#include "numkong/dots/cdna3.cuh"     // `nk_mfma_bf16_cdna3_`, `nk_dot_i8x4_cdna3_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Configuration

enum {
    nk_attention_narrow_depth_cdna3_k = 128,
    nk_attention_wide_depth_cdna3_k = 256,
    nk_attention_row_padding_cdna3_k = 16,
    nk_attention_wave_rows_cdna3_k = 32,
    nk_attention_steps_cdna3_k = 8,
    nk_attention_tiles_cdna3_k = nk_attention_wide_depth_cdna3_k / 16,
};

#pragma endregion Configuration

#pragma region Conversions

/** Rounds @p value to the nearest BF16, ties to even; a NaN keeps its sign and top payload bits. */
NUMKONG_DEVICE nk_u32_t nk_f32_to_bf16_cdna3_(nk_f32_t value) {
    nk_u32_t const bits = __float_as_uint(value);
    // Rounding could carry a NaN into infinity or zero
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return (bits >> 16) | 0x0040u;
    return (bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16;
}

NUMKONG_DEVICE nk_u32_t nk_f32_to_f16_cdna3_(nk_f32_t value) { return __half_as_ushort(__float2half_rn(value)); }

/** Eight E2M1 codes of @p codes, the lowest in the low nibble, times their UE4M3 block @p scale as
 *  four F16 pairs in element order: exact, as F16 holds every such product. */
NUMKONG_DEVICE uint4 nk_e2m1x8_scaled_to_f16x8_cdna3_(nk_u32_t codes, nk_f32_t scale) {
    nk_u32_t pairs[4];
#pragma unroll 4
    for (unsigned pair = 0; pair != 4; ++pair)
        pairs[pair] = nk_f32_to_f16_cdna3_(nk_e2m1_nibble_to_f32_simt_((codes >> (pair * 8)) & 0xFu) * scale) |
                      (nk_f32_to_f16_cdna3_(nk_e2m1_nibble_to_f32_simt_((codes >> (pair * 8 + 4)) & 0xFu) * scale)
                       << 16);
    return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

#pragma endregion Conversions

#pragma region Staging

/** Copies @p rows rows of @p row_bytes from a position-major plane at @p first_position into
 *  128-byte slabs of a panel's rows, chunks placed by
 *  @c nk_swizzled_offset_xor_folded_row_simt_. */
NUMKONG_DEVICE void nk_attention_stage_rows_cdna3_(unsigned char *shared, unsigned char const *plane,
                                                   nk_size_t first_position, unsigned rows, unsigned row_bytes) {
    unsigned const chunks_per_row = row_bytes >> 4;
    for (unsigned chunk = threadIdx.x; chunk < rows * chunks_per_row; chunk += nk_attention_threads_k) {
        unsigned const row = chunk / chunks_per_row, column = chunk - row * chunks_per_row;
        nk_byte_t *placed = shared + (column >> 3) * nk_attention_panel_k * nk_cross_slab_bytes_cdna3_k +
                            nk_swizzled_offset_xor_folded_row_simt_(row, (column & 7) << 4,
                                                                    nk_cross_slab_bytes_cdna3_k);
        *(uint4 *)placed = *(uint4 const *)(plane + (first_position + row) * row_bytes + (column << 4));
    }
}

/** Stages a panel of BF16 V as Vᵀ, depth rows of 64 slots @p stride bytes apart: rows transpose
 *  into the slot order. */
NUMKONG_DEVICE void nk_attention_stage_values_bf16_cdna3_(unsigned char *shared, unsigned char const *plane,
                                                          nk_size_t positions_padded, nk_size_t first_position,
                                                          unsigned row_bytes, unsigned stride) {
    // Consecutive threads take consecutive positions, so each depth row's stores stay contiguous.
    for (unsigned chunk = threadIdx.x; chunk < (row_bytes >> 4) * nk_attention_panel_k;
         chunk += nk_attention_threads_k) {
        unsigned const position = chunk & (nk_attention_panel_k - 1), column = chunk / nk_attention_panel_k;
        uint4 const halves = *(uint4 const *)(plane + (first_position + position) * row_bytes + (column << 4));
        nk_u32_t const words[4] = {halves.x, halves.y, halves.z, halves.w};
        unsigned char *destination = shared + column * 8 * stride + nk_attention_slot_simt_(position) * 2;
#pragma unroll 8
        for (unsigned element = 0; element != 8; ++element)
            *(unsigned short *)(destination + element * stride) = (unsigned short)(words[element / 2] >>
                                                                                   (element % 2 * 16));
    }
}

/** Stages a panel of 1-byte V as Vᵀ, depth rows of 64 slots @p stride bytes apart: the codes copy
 *  the pack's transposed rows. */
NUMKONG_DEVICE void nk_attention_stage_values_b8_cdna3_(unsigned char *shared, unsigned char const *plane,
                                                        nk_size_t positions_padded, nk_size_t first_position,
                                                        unsigned row_bytes, unsigned stride) {
    for (unsigned chunk = threadIdx.x; chunk < row_bytes * 4; chunk += nk_attention_threads_k) {
        unsigned const row = chunk >> 2, column = chunk & 3;
        *(uint4 *)(shared + row * stride + (column << 4)) = *(uint4 const *)(plane + row * positions_padded +
                                                                             first_position + (column << 4));
    }
}

/** Loads @p words words, 4 to 16, of a lane's fragment at @p offset of a staged @p row, as zeros
 *  from @p valid_bytes on, which only ever falls between 16-byte chunks. */
NUMKONG_DEVICE void nk_attention_load_fragment_cdna3_(unsigned char const *row, unsigned offset, unsigned valid_bytes,
                                                      unsigned words, nk_u32_t *fragment) {
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk) {
        if (chunk * 4 >= words) continue;
        uint4 bytes = make_uint4(0, 0, 0, 0);
        if (offset + chunk * 16 < valid_bytes) bytes = *(uint4 const *)(row + offset + chunk * 16);
        fragment[chunk * 4 + 0] = bytes.x, fragment[chunk * 4 + 1] = bytes.y;
        fragment[chunk * 4 + 2] = bytes.z, fragment[chunk * 4 + 3] = bytes.w;
    }
}

/** @c nk_attention_load_fragment_cdna3_ from K row @p position of the panel @p keys as
 *  @c nk_attention_stage_rows_cdna3_ staged it, @p row_bytes long. */
NUMKONG_DEVICE void nk_attention_load_key_fragment_cdna3_(nk_byte_t const *keys, unsigned position, unsigned offset,
                                                          unsigned row_bytes, unsigned words, nk_u32_t *fragment) {
#pragma unroll 4
    for (unsigned chunk = 0; chunk != 4; ++chunk) {
        if (chunk * 4 >= words) continue;
        uint4 bytes = make_uint4(0, 0, 0, 0);
        if (offset + chunk * 16 < row_bytes) {
            unsigned const column = (offset >> 4) + chunk;
            bytes = *(uint4 const *)(keys + (column >> 3) * nk_attention_panel_k * nk_cross_slab_bytes_cdna3_k +
                                     nk_swizzled_offset_xor_folded_row_simt_(position, (column & 7) << 4,
                                                                             nk_cross_slab_bytes_cdna3_k));
        }
        fragment[chunk * 4 + 0] = bytes.x, fragment[chunk * 4 + 1] = bytes.y;
        fragment[chunk * 4 + 2] = bytes.z, fragment[chunk * 4 + 3] = bytes.w;
    }
}

/** Widens the work item's NVFP4 Q rows into F16 rows @p row_stride bytes apart, zero past the
 *  depth and the rows. Query rows need not be 4-byte aligned, so codes are read byte by byte. */
NUMKONG_DEVICE void nk_attention_stage_queries_nvfp4_cdna3_(nk_attention_arguments_t const *arguments,
                                                            nk_attention_work_t const *work, nk_byte_t *queries,
                                                            unsigned rows, unsigned row_stride, unsigned depth_padded) {
    unsigned const depth = (unsigned)arguments->depth, chunks_per_row = depth_padded / 8;
    for (unsigned chunk = threadIdx.x; chunk < rows * chunks_per_row; chunk += nk_attention_threads_k) {
        unsigned const local = chunk / chunks_per_row, column = chunk - local * chunks_per_row;
        uint4 pairs = make_uint4(0, 0, 0, 0);
        if (local < work->row_count && column * 8 < depth) {
            nk_size_t const row = work->row_first + local;
            nk_size_t const token = work->query_first + row / work->heads_selected;
            nk_size_t const head = work->head_first + row % work->heads_selected;
            nk_byte_t const *codes = arguments->queries + token * arguments->query_stride + head * depth / 2 +
                                     column * 4;
            nk_u32_t const word = codes[0] | (codes[1] << 8) | (codes[2] << 16) | ((nk_u32_t)codes[3] << 24);
            pairs = nk_e2m1x8_scaled_to_f16x8_cdna3_(
                word,
                nk_attention_scale_ue4m3_simt_(
                    arguments->query_scales[token * arguments->query_scales_stride + head * depth / 16 + column / 2]));
        }
        *(uint4 *)(queries + local * row_stride + column * 16) = pairs;
    }
}

/** Widens @p rows NVFP4 K rows of @p codes_bytes from a position-major plane at @p first_position
 *  into the F16 slabs of @c nk_attention_stage_rows_cdna3_, @p row_bytes a row, zero past it. */
NUMKONG_DEVICE void nk_attention_decode_keys_nvfp4_cdna3_(nk_byte_t *shared, nk_byte_t const *plane,
                                                          nk_size_t first_position, unsigned rows, unsigned codes_bytes,
                                                          unsigned row_bytes, unsigned depth) {
    unsigned const chunks_per_row = row_bytes >> 4;
    for (unsigned chunk = threadIdx.x; chunk < rows * chunks_per_row; chunk += nk_attention_threads_k) {
        unsigned const row = chunk / chunks_per_row, column = chunk - row * chunks_per_row;
        nk_byte_t const *codes = plane + (first_position + row) * codes_bytes;
        uint4 pairs = make_uint4(0, 0, 0, 0);
        if (column * 8 < depth)
            pairs = nk_e2m1x8_scaled_to_f16x8_cdna3_(*(nk_u32_t const *)(codes + column * 4),
                                                     nk_attention_scale_ue4m3_simt_(codes[depth / 2 + column / 2]));
        *(uint4 *)(shared + (column >> 3) * nk_attention_panel_k * nk_cross_slab_bytes_cdna3_k +
                   nk_swizzled_offset_xor_folded_row_simt_(row, (column & 7) << 4,
                                                           nk_cross_slab_bytes_cdna3_k)) = pairs;
    }
}

/** Widens a panel of an NVFP4 V plane into the F16 Vᵀ of @c nk_attention_stage_values_bf16_cdna3_,
 *  depth rows of 64 slots @p stride bytes apart, each slot times its own position's block scale,
 *  zero past the depth. The plane's codes already sit in slot order, two slots a byte. Blocks of
 *  NaN scale stage zeros, and the padding of each block's first row holds their positions' bits
 *  for @c nk_attention_value_nans_nvfp4_cdna3_. */
NUMKONG_DEVICE void nk_attention_decode_values_nvfp4_cdna3_(nk_byte_t *shared, nk_byte_t const *plane,
                                                            nk_size_t positions_padded, nk_size_t first_position,
                                                            unsigned depth, unsigned depth_padded, unsigned stride) {
    nk_byte_t const *scales = plane + depth * (positions_padded / 2) + first_position * (depth / 16);
    unsigned const position_in_panel = threadIdx.x % nk_attention_panel_k;
    for (unsigned block = threadIdx.x / nk_attention_panel_k; block < depth / 16;
         block += nk_attention_threads_k / nk_attention_panel_k) {
        nk_u64_t const nan_positions = __ballot((scales[position_in_panel * (depth / 16) + block] & 0x7Fu) == 0x7Fu);
        nk_u32_t *const nan_words = (nk_u32_t *)(shared + block * 16 * stride + nk_attention_panel_k * 2);
        if (position_in_panel % 32 == 0)
            nan_words[position_in_panel / 32] = (nk_u32_t)(nan_positions >>
                                                           (position_in_panel % nk_warp_lanes_rocm_()));
    }
    // Consecutive threads take consecutive slots of one depth row, so code loads stay contiguous.
    for (unsigned chunk = threadIdx.x; chunk < depth_padded * (nk_attention_panel_k / 8);
         chunk += nk_attention_threads_k) {
        unsigned const element = chunk / (nk_attention_panel_k / 8),
                       first_slot = chunk % (nk_attention_panel_k / 8) * 8;
        nk_u32_t pairs[4] = {0, 0, 0, 0};
        if (element < depth) {
            nk_u32_t const codes = *(nk_u32_t const *)(plane + element * (positions_padded / 2) +
                                                       (first_position + first_slot) / 2);
#pragma unroll 8
            for (unsigned slot = 0; slot != 8; ++slot) {
                unsigned const position = (unsigned)nk_attention_slot_position_simt_(first_slot + slot);
                unsigned const scale = scales[position * (depth / 16) + element / 16];
                // A NaN times a hidden row's zero weight would still reach that row's output
                nk_f32_t const value = (scale & 0x7Fu) == 0x7Fu
                                           ? 0.0f
                                           : nk_e2m1_nibble_to_f32_simt_((codes >> (slot * 4)) & 0xFu) *
                                                 nk_attention_scale_ue4m3_simt_(scale);
                pairs[slot / 2] |= nk_f32_to_f16_cdna3_(value) << (slot % 2 * 16);
            }
        }
        *(uint4 *)(shared + element * stride + first_slot * 2) = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
    }
}

/** Sets to NaN those of the @p rows output rows from @p first_row in a depth tile's @p output that
 *  see a position whose V block of NaN scale @c nk_attention_decode_values_nvfp4_cdna3_ zeroed. */
NUMKONG_DEVICE void nk_attention_value_nans_nvfp4_cdna3_(nk_byte_t const *shared, unsigned depth_tile, unsigned stride,
                                                         nk_diagonal_band_t band, nk_size_t length,
                                                         nk_size_t panel_position, nk_attention_work_t const *work,
                                                         unsigned first_row, unsigned rows, nk_fui32_t *output) {
    nk_u32_t const *positions = (nk_u32_t const *)(shared + depth_tile * 16 * stride + nk_attention_panel_k * 2);
    if (!(positions[0] | positions[1])) return;
    for (unsigned row = 0; row < rows && first_row + row < work->row_count; ++row) {
        nk_i64_t const position = nk_attention_row_position_simt_(work, first_row + row, length);
        nk_u32_t const visible_low = nk_diagonal_band_row_mask_simt_(band, position, panel_position, length);
        nk_u32_t const visible_high = nk_diagonal_band_row_mask_simt_(band, position, panel_position + 32, length);
        if ((visible_low & positions[0]) | (visible_high & positions[1])) output[row].u = 0x7FC00000u;
    }
}

#pragma endregion Staging

#pragma region Launch

/** Shared bytes a block needs: the K panel in whole slabs, then Vᵀ, which Q shares ahead of the
 *  first panel. */
NUMKONG_INLINE nk_size_t nk_attention_shared_bytes_cdna3_(nk_size_t element_bytes, nk_size_t depth) {
    nk_size_t const row_bytes = nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k);
    nk_size_t const keys = nk_attention_panel_k * nk_size_round_up_to_multiple_(row_bytes, nk_cross_slab_bytes_cdna3_k);
    nk_size_t const queries = nk_attention_panel_k * (row_bytes + nk_attention_row_padding_cdna3_k);
    nk_size_t const values = row_bytes / element_bytes *
                             (nk_attention_panel_k * element_bytes + nk_attention_row_padding_cdna3_k);
    return keys + (values > queries ? values : queries);
}

/**
 *  @brief Validates the contract and launches the kernel for the depth's width, or the fallback
 *      past it or past the device's shared memory, with as many blocks as stay resident.
 *  @param[in] element_bytes Bytes of one input element: 2 or 1.
 *  @param[in] score_scale Undoes the power of two that converting Q and K puts on scores, or 1.
 *  @param[in] output_scale Undoes the power of two that converting V puts on the output, or 1.
 */
NUMKONG_INLINE nk_status_t nk_attention_launch_cdna3_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, nk_size_t element_bytes,
    void const *queries, void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count,
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_f32_t score_scale, nk_f32_t output_scale,
    nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (((nk_size_t)packed & 15) || (((nk_size_t)output | output_stride) & 3)) return nk_misaligned_k;
    if (key_value_head_count == 0 || head_count % key_value_head_count != 0) return nk_unexpected_dimensions_k;
    if (tasks_begin >= tasks_end || depth == 0) return nk_success_k;
    nk_attention_arguments_t arguments = nk_attention_arguments_init_simt_(
        queries, packed, output, log_sum_exp, head_count, key_value_head_count, depth, query_offsets, query_token_count,
        query_stride, output_stride, scale, score_scale, output_scale, keys_before, keys_after, tasks_begin, tasks_end);
    nk_attention_width_t const width = depth <= nk_attention_narrow_depth_cdna3_k ? nk_attention_width_128_k
                                                                                  : nk_attention_width_256_k;
    nk_size_t const width_depth = width == nk_attention_width_128_k ? nk_attention_narrow_depth_cdna3_k
                                                                    : nk_attention_wide_depth_cdna3_k;
    int shared_limit = 0;
    nk_status_t const status = nk_device_attribute_rocm_(hipDeviceAttributeMaxSharedMemoryPerBlock, &shared_limit,
                                                         stream);
    if (status != nk_success_k) return status;
    if (depth > nk_attention_wide_depth_cdna3_k ||
        nk_attention_shared_bytes_cdna3_(element_bytes, width_depth) > (nk_size_t)shared_limit)
        return nk_launch_resident_rocm_(fallback_kernel, nk_attention_threads_k, 0, NUMKONG_SIZE_MAX, &arguments,
                                        stream);
    return nk_launch_resident_rocm_(width == nk_attention_width_128_k ? narrow_kernel : wide_kernel,
                                    nk_attention_threads_k, nk_attention_shared_bytes_cdna3_(element_bytes, depth),
                                    NUMKONG_SIZE_MAX, &arguments, stream);
}

/** The launch for NVFP4, with the query scales the kernels read, on the shared memory of the F16
 *  rows its codes widen into, falling back where that and the scheduler's outgrow the device. */
NUMKONG_INLINE nk_status_t nk_attention_launch_nvfp4_cdna3_(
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
    nk_attention_width_t const width = depth <= nk_attention_narrow_depth_cdna3_k ? nk_attention_width_128_k
                                                                                  : nk_attention_width_256_k;
    int shared_limit = 0;
    nk_status_t const status = nk_device_attribute_rocm_(hipDeviceAttributeMaxSharedMemoryPerBlock, &shared_limit,
                                                         stream);
    if (status != nk_success_k) return status;
    nk_size_t const shared_bytes = depth <= nk_attention_wide_depth_cdna3_k ? nk_attention_shared_bytes_cdna3_(2, depth)
                                                                            : 0;
    // The scheduler's static prefix and warp totals count against the same limit
    nk_size_t const schedule_bytes = (nk_attention_threads_k + 1 + nk_attention_threads_k / 32) * sizeof(nk_u64_t);
    if (!shared_bytes || shared_bytes + schedule_bytes > (nk_size_t)shared_limit)
        return nk_launch_resident_rocm_(fallback_kernel, nk_attention_threads_k, 0, NUMKONG_SIZE_MAX, &arguments,
                                        stream);
    return nk_launch_resident_rocm_(width == nk_attention_width_128_k ? narrow_kernel : wide_kernel,
                                    nk_attention_threads_k, shared_bytes, NUMKONG_SIZE_MAX, &arguments, stream);
}

#pragma endregion Launch

#pragma region Fragments

/** Reads @p value from lane @p source of the whole 64-lane wavefront. */
NUMKONG_DEVICE nk_f32_t nk_shuffle_f32_cdna3_(nk_f32_t value, unsigned source) {
    return __shfl(value, (int)source, 64);
}

/** Slot of a panel's Vᵀ that row @p row of Sᵀ tile @p tile covers, so each lane's scores are the
 *  probabilities in the order its V operand reads them: 32 slots per P · V step in 8 per lane
 *  group for 16-bit weights. */
NUMKONG_DEVICE unsigned nk_attention_tile_slot_b16_cdna3_(unsigned tile, unsigned row) {
    return (tile >> 1) * 32 + (row >> 2) * 8 + (tile & 1) * 4 + (row & 3);
}

/** The slot for 8-bit weights: 64 slots in 16 per lane group. */
NUMKONG_DEVICE unsigned nk_attention_tile_slot_b8_cdna3_(unsigned tile, unsigned row) {
    return (row >> 2) * 16 + tile * 4 + (row & 3);
}

NUMKONG_DEVICE void nk_attention_weights_bf16_cdna3_(nk_f32_t const probabilities[16], nk_u32_t packed[4],
                                                     nk_f32_t *sum) {
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word) {
        nk_u32_t const low = nk_f32_to_bf16_cdna3_(probabilities[word * 2]);
        nk_u32_t const high = nk_f32_to_bf16_cdna3_(probabilities[word * 2 + 1]);
        packed[word] = low | (high << 16);
        *sum += __uint_as_float(low << 16) + __uint_as_float(high << 16);
    }
}

NUMKONG_DEVICE void nk_attention_weights_f16_cdna3_(nk_f32_t const probabilities[16], nk_u32_t packed[4],
                                                    nk_f32_t *sum) {
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word) {
        nk_u32_t const low = nk_f32_to_f16_cdna3_(probabilities[word * 2]);
        nk_u32_t const high = nk_f32_to_f16_cdna3_(probabilities[word * 2 + 1]);
        packed[word] = low | (high << 16);
        *sum += __half2float(__ushort_as_half((unsigned short)low)) +
                __half2float(__ushort_as_half((unsigned short)high));
    }
}

/** U8 weights round(255 · p), the max-scoring position landing on 255, offset by −128 into I8 for
 *  the signed MFMA; the tile adds 128 · Σ V back. */
NUMKONG_DEVICE void nk_attention_weights_u8_cdna3_(nk_f32_t const probabilities[16], nk_u32_t packed[4],
                                                   nk_f32_t *sum) {
    nk_u32_t total = 0;
#pragma unroll 4
    for (unsigned word = 0; word != 4; ++word) {
        nk_u32_t bytes = 0;
#pragma unroll 4
        for (unsigned index = 0; index != 4; ++index) {
            nk_u32_t const weight = (nk_u32_t)(probabilities[word * 4 + index] * 255.0f + 0.5f);
            bytes |= weight << (index * 8), total += weight;
        }
        packed[word] = bytes ^ 0x80808080u;
    }
    *sum += (nk_f32_t)total;
}

/** The sum @c nk_attention_weights_bf16_cdna3_ adds for a probability of one, the unit a row's
 *  weights sum counts in. */
NUMKONG_DEVICE nk_f32_t nk_attention_weight_unit_bf16_cdna3_(void) {
    nk_f32_t probabilities[16] = {1};
    nk_u32_t packed[4];
    nk_f32_t unit = 0;
    nk_attention_weights_bf16_cdna3_(probabilities, packed, &unit);
    return unit;
}

/** The sum @c nk_attention_weights_f16_cdna3_ adds for a probability of one. */
NUMKONG_DEVICE nk_f32_t nk_attention_weight_unit_f16_cdna3_(void) {
    nk_f32_t probabilities[16] = {1};
    nk_u32_t packed[4];
    nk_f32_t unit = 0;
    nk_attention_weights_f16_cdna3_(probabilities, packed, &unit);
    return unit;
}

/** The sum @c nk_attention_weights_u8_cdna3_ adds for a probability of one. */
NUMKONG_DEVICE nk_f32_t nk_attention_weight_unit_u8_cdna3_(void) {
    nk_f32_t probabilities[16] = {1};
    nk_u32_t packed[4];
    nk_f32_t unit = 0;
    nk_attention_weights_u8_cdna3_(probabilities, packed, &unit);
    return unit;
}

#pragma endregion Fragments

#pragma region Tile

/** Where one block's work item sits: the steps and tiles its depth takes, the shared
 *  buffers that stage a panel, the packed planes it comes from, and what the band hides
 *  from each wave's rows. */
typedef struct {
    unsigned step_bytes, step_words, depth_padded;
    unsigned row_bytes, row_stride, value_stride;
    unsigned step_mask, tile_mask, store_mask;
    unsigned char *keys_shared, *values_shared, *queries_shared;
    unsigned char const *keys_plane, *values_plane;
    nk_size_t length, positions_padded;
    nk_diagonal_band_t band;
    unsigned tile_rows[2];
    nk_i64_t tile_first[2], lane_rows[2];
    unsigned panel_first, panel_end;
} nk_attention_frame_cdna3_t;

/**
 *  @brief Places one work item on one block: the depth steps of Sᵀ and the tiles of P · V its
 *      @p width and the head's depth take, its shared buffers, and the panels its rows see.
 *  @param[in] mask Whether panels crossing the band's edges mask their scores, see
 *      @c nk_attention_mask_t; panels past the segment's keys always do.
 *  @param[in] element_bytes Bytes of one element as staged in shared memory: 2 for BF16 and for
 *      NVFP4 widened to F16, 1 for 8-bit codes.
 *  @param[in] plane_row_bytes Bytes of one row of the pack's K and V planes, before any widening.
 *  @param[in] step_bytes Bytes of depth one step of Sᵀ reads: 64, or 128 for the E4M3 MFMA.
 */
NUMKONG_DEVICE nk_attention_frame_cdna3_t nk_attention_frame_cdna3_(nk_attention_width_t width,
                                                                    nk_attention_mask_t mask, unsigned element_bytes,
                                                                    nk_size_t plane_row_bytes, unsigned step_bytes,
                                                                    nk_attention_arguments_t const *arguments,
                                                                    nk_attention_work_t const *work,
                                                                    nk_byte_t *shared) {
    nk_attention_frame_cdna3_t frame;
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6, column = lane & 15;
    frame.step_bytes = step_bytes, frame.step_words = step_bytes / 16;
    unsigned const width_depth = width == nk_attention_width_128_k ? nk_attention_narrow_depth_cdna3_k
                                                                   : nk_attention_wide_depth_cdna3_k;
    unsigned const width_steps = (unsigned)nk_size_divide_round_up_(width_depth * element_bytes, step_bytes),
                   width_tiles = width_depth / 16;

    nk_size_t const depth = arguments->depth;
    frame.row_bytes = (unsigned)nk_size_round_up_to_multiple_(depth * element_bytes, nk_attention_step_bytes_k);
    frame.depth_padded = frame.row_bytes / element_bytes;
    frame.row_stride = frame.row_bytes + nk_attention_row_padding_cdna3_k;
    frame.value_stride = nk_attention_panel_k * element_bytes + nk_attention_row_padding_cdna3_k;
    unsigned const depth_steps = nk_u32_divide_round_up_(frame.row_bytes, step_bytes);
    // Loops run to the register arrays' fixed bounds and skip steps and tiles by these masks, as a
    // bound known only after inlining leaves them rolled and the arrays in scratch.
    unsigned const width_step_mask = (1u << width_steps) - 1;
    frame.step_mask = ((1u << depth_steps) - 1) & width_step_mask;
    unsigned const depth_tiles = (unsigned)nk_size_divide_round_up_(depth, 16),
                   width_tile_mask = (1u << width_tiles) - 1;
    frame.tile_mask = ((1u << depth_tiles) - 1) & width_tile_mask;
    frame.store_mask = (column < depth ? (1u << (unsigned)nk_size_divide_round_up_(depth - column, 16)) - 1 : 0) &
                       width_tile_mask;
    frame.keys_shared = shared;
    frame.values_shared = shared + nk_attention_panel_k * (unsigned)nk_size_round_up_to_multiple_(
                                                              frame.row_bytes, nk_cross_slab_bytes_cdna3_k);
    // Q is staged where V goes, and read into registers before the first V lands.
    frame.queries_shared = frame.values_shared;

    nk_size_t plane_bytes;
    frame.keys_plane = nk_attention_keys_plane_simt_(arguments, work, plane_row_bytes, &frame.length, &plane_bytes);
    frame.values_plane = frame.keys_plane + arguments->key_value_head_count * plane_bytes;
    frame.positions_padded = plane_bytes / plane_row_bytes;

    // Lane `column` holds row `column` of each query tile, whose 16 rows classify panels together.
    frame.band = nk_attention_kernel_band_simt_(mask, arguments);
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile) {
        unsigned const tile_local = wave * nk_attention_wave_rows_cdna3_k + tile * 16;
        frame.tile_rows[tile] = work->row_count > tile_local ? min((unsigned)work->row_count - tile_local, 16u) : 0;
        frame.tile_first[tile] = nk_attention_row_position_simt_(work, tile_local, frame.length);
        frame.lane_rows[tile] = nk_attention_row_position_simt_(work, tile_local + column, frame.length);
    }
    nk_size_t block_begin, block_end;
    nk_attention_rows_keys_simt_(frame.band, nk_attention_row_position_simt_(work, 0, frame.length),
                                 nk_attention_row_position_simt_(work, work->row_count - 1, frame.length), frame.length,
                                 &block_begin, &block_end);
    frame.panel_first = (unsigned)(block_begin / nk_attention_panel_k);
    frame.panel_end = block_begin < block_end ? (unsigned)nk_size_divide_round_up_(block_end, nk_attention_panel_k)
                                              : frame.panel_first;
    return frame;
}

/** Which tiles of a panel the band lets a wave's rows see: @p active ones, and of those the
 *  @p masked ones it cuts, whose lanes get the @p visible bits of their own row. */
NUMKONG_DEVICE void nk_attention_coverage_cdna3_(nk_attention_frame_cdna3_t const *frame,
                                                 nk_attention_work_t const *work, nk_size_t panel_position,
                                                 int active[2], int masked[2], nk_u32_t visible[2][2]) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6, column = lane & 15;
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile) {
        nk_diagonal_band_coverage_t const coverage = nk_attention_tile_coverage_simt_(
            frame->band, frame->tile_first[tile], frame->tile_rows[tile], panel_position, nk_attention_panel_k,
            frame->length);
        active[tile] = coverage != nk_diagonal_band_outside_k;
        masked[tile] = coverage != nk_diagonal_band_inside_k;
        if (!masked[tile] || wave * nk_attention_wave_rows_cdna3_k + tile * 16 + column >= work->row_count) continue;
        visible[tile][0] = nk_diagonal_band_row_mask_simt_(frame->band, frame->lane_rows[tile], panel_position,
                                                           frame->length);
        visible[tile][1] = nk_diagonal_band_row_mask_simt_(frame->band, frame->lane_rows[tile], panel_position + 32,
                                                           frame->length);
    }
}

/** Scales a tile's raw scores to base 2, converting exact I32 ones first as @p epilogue says. */
NUMKONG_DEVICE void nk_attention_scale_cdna3_(nk_cross_epilogue_t epilogue, nk_fui32_t tile_scores[4][4],
                                              nk_f32_t scale2) {
#pragma unroll 4
    for (unsigned position_tile = 0; position_tile != 4; ++position_tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            nk_fui32_t *score = &tile_scores[position_tile][element];
            score->f = (epilogue == nk_cross_epilogue_i32_to_f32_k ? (nk_f32_t)score->i : score->f) * scale2;
        }
}

/** Zeroes the Sᵀ tiles of both of a wave's query tiles. */
NUMKONG_DEVICE void nk_attention_clear_scores_cdna3_(nk_fui32_t tile_scores[2][4][4]) {
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 4
        for (unsigned position_tile = 0; position_tile != 4; ++position_tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element) tile_scores[tile][position_tile][element].u = 0;
}

/** Sets the scores of a tile the band cuts to −∞ where this lane's row does not see the position,
 *  @p visible holding the row's bits, and the slots placed for P · V weights of @p weight_bytes. */
NUMKONG_DEVICE void nk_attention_mask_cdna3_(nk_fui32_t tile_scores[4][4], nk_u32_t const visible[2],
                                             unsigned weight_bytes) {
    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const group = (threadIdx.x & 63) >> 4;
#pragma unroll 4
    for (unsigned position_tile = 0; position_tile != 4; ++position_tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            unsigned const row = group * 4 + element;
            unsigned const offset = (unsigned)nk_attention_slot_position_simt_(
                weight_bytes == 2 ? nk_attention_tile_slot_b16_cdna3_(position_tile, row)
                                  : nk_attention_tile_slot_b8_cdna3_(position_tile, row));
            nk_u32_t const word = offset < 32 ? visible[0] : visible[1];
            if (!((word >> (offset & 31)) & 1)) tile_scores[position_tile][element].f = negative_infinity;
        }
}

/** Folds a tile's panel maxima into its row's @p row_max and rescales @p row_sum, returning what
 *  the exponentials subtract and the factor the output needs in @p correction. */
NUMKONG_DEVICE nk_f32_t nk_attention_statistics_cdna3_(nk_fui32_t const tile_scores[4][4], nk_f32_t *row_max,
                                                       nk_f32_t *row_sum, nk_f32_t *correction) {
    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    nk_f32_t chunk_max = negative_infinity;
#pragma unroll 4
    for (unsigned position_tile = 0; position_tile != 4; ++position_tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            chunk_max = fmaxf(chunk_max, tile_scores[position_tile][element].f);
    // The other 3 lane groups hold the rest of this lane's query row.
    chunk_max = fmaxf(chunk_max, nk_shuffle_xor_f32_rocm_(chunk_max, 16));
    chunk_max = fmaxf(chunk_max, nk_shuffle_xor_f32_rocm_(chunk_max, 32));
    nk_f32_t const new_max = fmaxf(*row_max, chunk_max);
    // Subtracting 0 while every key so far is masked keeps `exp2(-∞ - max)` from NaN.
    nk_f32_t const subtrahend = new_max == negative_infinity ? 0.0f : new_max;
    *correction = nk_f32_exp2_rocm_(*row_max - subtrahend);
    *row_max = new_max;
    *row_sum *= *correction;
    return subtrahend;
}

/** Writes the rows' outputs, times @p output_scale, and log-sum-exps, @p unit being what the
 *  dtype's weights add for a probability of one. */
NUMKONG_DEVICE void nk_attention_finish_cdna3_(nk_attention_frame_cdna3_t const *frame,
                                               nk_fui32_t output[2][nk_attention_tiles_cdna3_k][4], nk_f32_t row_max[2],
                                               nk_f32_t row_sum[2], nk_f32_t unit, nk_f32_t output_scale,
                                               nk_attention_arguments_t const *arguments,
                                               nk_attention_work_t const *work) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6, group = lane >> 4, column = lane & 15;
    nk_f32_t inverses[2][4];
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile) {
        nk_f32_t total = row_sum[tile];
        total += nk_shuffle_xor_f32_rocm_(total, 16);
        total += nk_shuffle_xor_f32_rocm_(total, 32);
        // Lanes 0 to 15 hold one score row each, the rows the log-sum-exp needs.
        unsigned const score_local = wave * nk_attention_wave_rows_cdna3_k + tile * 16 + column;
        nk_f32_t *const log_sum_exp_slot = group == 0 && score_local < work->row_count
                                               ? nk_attention_log_sum_exp_slot_simt_(arguments, work, score_local)
                                               : NUMKONG_NULL;
        if (log_sum_exp_slot) *log_sum_exp_slot = nk_attention_log_sum_exp_simt_(row_max[tile], total, unit);
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element) {
            nk_f32_t const sum = nk_shuffle_f32_cdna3_(total, group * 4 + element);
            // The partition divides first, so a tensor scale near F32's smallest keeps its outputs
            inverses[tile][element] = sum > 0 ? 1.0f / sum : 0.0f;
        }
    }
#pragma unroll 8
    for (unsigned row = 0; row != 8; ++row) {
        unsigned const tile = row / 4, element = row % 4;
        unsigned const local = wave * nk_attention_wave_rows_cdna3_k + tile * 16 + group * 4 + element;
        if (local >= work->row_count) continue;
        nk_f32_t *destination = nk_attention_output_row_simt_(arguments, work, local);
#pragma unroll nk_attention_tiles_cdna3_k
        for (unsigned depth_tile = 0; depth_tile != nk_attention_tiles_cdna3_k; ++depth_tile)
            if ((frame->store_mask >> depth_tile) & 1)
                destination[depth_tile * 16 + column] = output[tile][depth_tile][element].f * inverses[tile][element] *
                                                        output_scale;
    }
}

/** Reads this lane's Sᵀ operands of every query tile and depth step, which the panels reuse. */
NUMKONG_DEVICE void nk_attention_load_queries_cdna3_(nk_attention_frame_cdna3_t const *frame,
                                                     nk_u32_t queries[2][nk_attention_steps_cdna3_k][8]) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6, group = lane >> 4, column = lane & 15;
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile) {
        unsigned char const *row = frame->queries_shared +
                                   (wave * nk_attention_wave_rows_cdna3_k + tile * 16 + column) * frame->row_stride;
#pragma unroll nk_attention_steps_cdna3_k
        for (unsigned step = 0; step != nk_attention_steps_cdna3_k; ++step)
            if ((frame->step_mask >> step) & 1)
                nk_attention_load_fragment_cdna3_(row, step * frame->step_bytes + group * frame->step_words * 4,
                                                  frame->row_bytes, frame->step_words, queries[tile][step]);
    }
}

/** Dynamic shared memory of a launch, the panel buffers of every work item a block walks. */
NUMKONG_DEVICE unsigned char *nk_attention_dynamic_shared_cdna3_(void) {
    extern __shared__ __attribute__((aligned(16))) unsigned char nk_attention_shared_cdna3_[];
    return nk_attention_shared_cdna3_;
}

#pragma endregion Tile

/*  Each covers a 4-word step of a lane's fragments in two of MI300's MFMAs, the first reading words
 *  0 and 1, the second words 2 and 3, as A and B share each lane's depth or slot mapping. */
#pragma region Steps

NUMKONG_DEVICE void nk_attention_scores_bf16_cdna3_(nk_fui32_t scores[4], nk_u32_t const keys[8],
                                                    nk_u32_t const queries[8]) {
    nk_mfma_bf16_cdna3_(scores, keys, queries);
    nk_mfma_bf16_cdna3_(scores, keys + 2, queries + 2);
}

NUMKONG_DEVICE void nk_attention_scores_f16_cdna3_(nk_fui32_t scores[4], nk_u32_t const keys[8],
                                                   nk_u32_t const queries[8]) {
    nk_mfma_f16_cdna3_(scores, keys, queries);
    nk_mfma_f16_cdna3_(scores, keys + 2, queries + 2);
}

NUMKONG_DEVICE void nk_attention_scores_i8_cdna3_(nk_fui32_t scores[4], nk_u32_t const keys[8],
                                                  nk_u32_t const queries[8]) {
    nk_mfma_i8_cdna3_(scores, keys, queries);
    nk_mfma_i8_cdna3_(scores, keys + 2, queries + 2);
}

NUMKONG_DEVICE void nk_attention_values_bf16_cdna3_(nk_fui32_t output[4], nk_u32_t const probabilities[4],
                                                    nk_u32_t const values[4]) {
    nk_mfma_bf16_cdna3_(output, probabilities, values);
    nk_mfma_bf16_cdna3_(output, probabilities + 2, values + 2);
}

NUMKONG_DEVICE void nk_attention_values_f16_cdna3_(nk_fui32_t output[4], nk_u32_t const probabilities[4],
                                                   nk_u32_t const values[4]) {
    nk_mfma_f16_cdna3_(output, probabilities, values);
    nk_mfma_f16_cdna3_(output, probabilities + 2, values + 2);
}

NUMKONG_DEVICE void nk_attention_values_i8_cdna3_(nk_fui32_t output[4], nk_u32_t const probabilities[4],
                                                  nk_u32_t const values[4]) {
    nk_mfma_i8_cdna3_(output, probabilities, values);
    nk_mfma_i8_cdna3_(output, probabilities + 2, values + 2);
}

#pragma endregion Steps

#pragma region Tile

/**
 *  @brief One BF16 work item on one block: Sᵀ, online softmax and P · V over every panel its rows
 *      see, then the output.
 *  @param[in] width The depths its registers hold, see @c nk_attention_width_t.
 *  @param[in] mask Whether panels crossing the band's edges mask their scores, see
 *      @c nk_attention_mask_t; panels past the segment's keys always do.
 *
 *  Lane l of wavefront w holds query row 32 × w + 16 × t + l % 16 of query tile t as the B operand
 *  of Sᵀ and the A operand of P · V, and rows 4 × (l / 16) + e of P · V's output, whose softmax
 *  corrections and sums it reads from the lanes holding those rows.
 */
NUMKONG_DEVICE void nk_attention_block_bf16_cdna3_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                   nk_attention_arguments_t const *arguments,
                                                   nk_attention_work_t const *work, unsigned char *shared) {

    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 63, group = lane >> 4, column = lane & 15;
    // Sᵀ reads 64 bytes of depth a step.
    nk_attention_frame_cdna3_t const frame = nk_attention_frame_cdna3_(
        width, mask, 2, nk_attention_row_bytes_simt_(nk_bf16_k, arguments->depth), 64, arguments, work, shared);
    nk_attention_stage_queries_b16_simt_(arguments, work, frame.queries_shared, nk_attention_block_rows_k,
                                         frame.row_stride, frame.depth_padded, 64);
    // Also retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    nk_u32_t queries[2][nk_attention_steps_cdna3_k][8];
    nk_attention_load_queries_cdna3_(&frame, queries);
    // Every Q read retires before the first V lands on it.
    __syncthreads();

    nk_f32_t row_max[2] = {negative_infinity, negative_infinity}, row_sum[2] = {0, 0};
    nk_fui32_t output[2][nk_attention_tiles_cdna3_k][4];
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll nk_attention_tiles_cdna3_k
        for (unsigned depth_tile = 0; depth_tile != nk_attention_tiles_cdna3_k; ++depth_tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element) output[tile][depth_tile][element].u = 0;
    nk_f32_t const scale2 = arguments->scale2 * arguments->score_scale;

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_size_t const panel_position = (nk_size_t)panel_index * nk_attention_panel_k;
        nk_attention_stage_rows_cdna3_(frame.keys_shared, frame.keys_plane, panel_position, nk_attention_panel_k,
                                       frame.row_bytes);
        nk_attention_stage_values_bf16_cdna3_(frame.values_shared, frame.values_plane, frame.positions_padded,
                                              panel_position, frame.row_bytes, frame.value_stride);
        __syncthreads();

        int active[2], masked[2];
        nk_u32_t visible[2][2] = {{0, 0}, {0, 0}};
        nk_attention_coverage_cdna3_(&frame, work, panel_position, active, masked, visible);

        nk_fui32_t tile_scores[2][4][4];
        nk_attention_clear_scores_cdna3_(tile_scores);
#pragma unroll nk_attention_steps_cdna3_k
        for (unsigned step = 0; step != nk_attention_steps_cdna3_k; ++step) {
            if (!((frame.step_mask >> step) & 1)) continue;
#pragma unroll 4
            for (unsigned position_tile = 0; position_tile != 4; ++position_tile) {
                unsigned const position = (unsigned)nk_attention_slot_position_simt_(
                    nk_attention_tile_slot_b16_cdna3_(position_tile, column));
                nk_u32_t keys[8];
                nk_attention_load_key_fragment_cdna3_(frame.keys_shared, position,
                                                      step * frame.step_bytes + group * frame.step_words * 4,
                                                      frame.row_bytes, frame.step_words, keys);
#pragma unroll 2
                for (unsigned tile = 0; tile != 2; ++tile)
                    if (active[tile])
                        nk_attention_scores_bf16_cdna3_(tile_scores[tile][position_tile], keys, queries[tile][step]);
            }
        }

        nk_u32_t probabilities[2][2][4];
        nk_f32_t correction[2] = {1.0f, 1.0f};
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile) {
            nk_attention_scale_cdna3_(nk_cross_epilogue_f32_k, tile_scores[tile], scale2);
            if (masked[tile]) nk_attention_mask_cdna3_(tile_scores[tile], visible[tile], 2);
            nk_f32_t const subtrahend = nk_attention_statistics_cdna3_(tile_scores[tile], &row_max[tile],
                                                                       &row_sum[tile], &correction[tile]);
#pragma unroll 2
            for (unsigned value_step = 0; value_step != 2; ++value_step) {
                nk_f32_t step_probabilities[16];
#pragma unroll 16
                for (unsigned index = 0; index != 16; ++index) {
                    unsigned const position_tile = value_step * 2 + (index / 4 & 1);
                    step_probabilities[index] = nk_f32_exp2_rocm_(tile_scores[tile][position_tile][index % 4].f -
                                                                  subtrahend);
                }
                nk_attention_weights_bf16_cdna3_(step_probabilities, probabilities[tile][value_step], &row_sum[tile]);
            }
        }

        // This lane's 4 rows of P · V output take the corrections the lanes of those rows hold.
        nk_f32_t row_corrections[2][4];
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                row_corrections[tile][element] = nk_shuffle_f32_cdna3_(correction[tile], group * 4 + element);

#pragma unroll nk_attention_tiles_cdna3_k
        for (unsigned depth_tile = 0; depth_tile != nk_attention_tiles_cdna3_k; ++depth_tile) {
            if (!((frame.tile_mask >> depth_tile) & 1)) continue;
            unsigned char const *values_row = frame.values_shared + (depth_tile * 16 + column) * frame.value_stride;
#pragma unroll 2
            for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 4
                for (unsigned element = 0; element != 4; ++element)
                    output[tile][depth_tile][element].f *= row_corrections[tile][element];
#pragma unroll 2
            for (unsigned value_step = 0; value_step != 2; ++value_step) {
                unsigned const slot = value_step * 32 + group * 8;
                nk_u32_t values[4];
                uint4 const halves = *(uint4 const *)(values_row + slot * 2);
                values[0] = halves.x, values[1] = halves.y, values[2] = halves.z, values[3] = halves.w;
#pragma unroll 2
                for (unsigned tile = 0; tile != 2; ++tile)
                    if (active[tile])
                        nk_attention_values_bf16_cdna3_(output[tile][depth_tile], probabilities[tile][value_step],
                                                        values);
            }
        }
        // Every read of the panel retires before the next one is staged over it.
        __syncthreads();
    }

    nk_attention_finish_cdna3_(&frame, output, row_max, row_sum, nk_attention_weight_unit_bf16_cdna3_(),
                               arguments->output_scale, arguments, work);
}

/**
 *  @brief Every @c bf16 work item of a launch, walked with a stride of the grid.
 *  @sa nk_attention_block_bf16_cdna3_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_bf16_cdna3_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                  nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_rocm_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_rocm_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x)
        nk_attention_block_bf16_cdna3_(width, mask, arguments, &work, nk_attention_dynamic_shared_cdna3_());
}

/**
 *  @brief One I8 work item on one block: exact integer scores, U8 probabilities offset into I8, and
 *      P · V sums converted per panel.
 *  @sa nk_attention_block_bf16_cdna3_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_block_i8_cdna3_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                 nk_attention_arguments_t const *arguments,
                                                 nk_attention_work_t const *work, unsigned char *shared) {

    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    unsigned const lane = threadIdx.x & 63, group = lane >> 4, column = lane & 15;
    // Sᵀ reads 64 bytes of depth a step.
    nk_attention_frame_cdna3_t const frame = nk_attention_frame_cdna3_(
        width, mask, 1, nk_attention_row_bytes_simt_(nk_i8_k, arguments->depth), 64, arguments, work, shared);
    nk_attention_stage_queries_b8_simt_(arguments, work, frame.queries_shared, nk_attention_block_rows_k,
                                        frame.row_stride, frame.depth_padded, 64);
    // Also retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    nk_u32_t queries[2][nk_attention_steps_cdna3_k][8];
    nk_attention_load_queries_cdna3_(&frame, queries);
    // Every Q read retires before the first V lands on it.
    __syncthreads();

    nk_f32_t row_max[2] = {negative_infinity, negative_infinity}, row_sum[2] = {0, 0};
    nk_fui32_t output[2][nk_attention_tiles_cdna3_k][4];
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll nk_attention_tiles_cdna3_k
        for (unsigned depth_tile = 0; depth_tile != nk_attention_tiles_cdna3_k; ++depth_tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element) output[tile][depth_tile][element].u = 0;
    nk_f32_t const scale2 = arguments->scale2 * arguments->score_scale;

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_size_t const panel_position = (nk_size_t)panel_index * nk_attention_panel_k;
        nk_attention_stage_rows_cdna3_(frame.keys_shared, frame.keys_plane, panel_position, nk_attention_panel_k,
                                       frame.row_bytes);
        nk_attention_stage_values_b8_cdna3_(frame.values_shared, frame.values_plane, frame.positions_padded,
                                            panel_position, frame.row_bytes, frame.value_stride);
        __syncthreads();

        int active[2], masked[2];
        nk_u32_t visible[2][2] = {{0, 0}, {0, 0}};
        nk_attention_coverage_cdna3_(&frame, work, panel_position, active, masked, visible);

        nk_fui32_t tile_scores[2][4][4];
        nk_attention_clear_scores_cdna3_(tile_scores);
#pragma unroll nk_attention_steps_cdna3_k
        for (unsigned step = 0; step != nk_attention_steps_cdna3_k; ++step) {
            if (!((frame.step_mask >> step) & 1)) continue;
#pragma unroll 4
            for (unsigned position_tile = 0; position_tile != 4; ++position_tile) {
                unsigned const position = (unsigned)nk_attention_slot_position_simt_(
                    nk_attention_tile_slot_b8_cdna3_(position_tile, column));
                nk_u32_t keys[8];
                nk_attention_load_key_fragment_cdna3_(frame.keys_shared, position,
                                                      step * frame.step_bytes + group * frame.step_words * 4,
                                                      frame.row_bytes, frame.step_words, keys);
#pragma unroll 2
                for (unsigned tile = 0; tile != 2; ++tile)
                    if (active[tile])
                        nk_attention_scores_i8_cdna3_(tile_scores[tile][position_tile], keys, queries[tile][step]);
            }
        }

        nk_u32_t probabilities[2][2][4];
        nk_f32_t correction[2] = {1.0f, 1.0f};
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile) {
            nk_attention_scale_cdna3_(nk_cross_epilogue_i32_to_f32_k, tile_scores[tile], scale2);
            if (masked[tile]) nk_attention_mask_cdna3_(tile_scores[tile], visible[tile], 1);
            nk_f32_t const subtrahend = nk_attention_statistics_cdna3_(tile_scores[tile], &row_max[tile],
                                                                       &row_sum[tile], &correction[tile]);
            // P · V takes 64 positions a step for 8-bit weights.
            nk_f32_t step_probabilities[16];
#pragma unroll 16
            for (unsigned index = 0; index != 16; ++index)
                step_probabilities[index] = nk_f32_exp2_rocm_(tile_scores[tile][index / 4][index % 4].f - subtrahend);
            nk_attention_weights_u8_cdna3_(step_probabilities, probabilities[tile][0], &row_sum[tile]);
        }

        // This lane's 4 rows of P · V output take the corrections the lanes of those rows hold.
        nk_f32_t row_corrections[2][4];
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                row_corrections[tile][element] = nk_shuffle_f32_cdna3_(correction[tile], group * 4 + element);

#pragma unroll nk_attention_tiles_cdna3_k
        for (unsigned depth_tile = 0; depth_tile != nk_attention_tiles_cdna3_k; ++depth_tile) {
            if (!((frame.tile_mask >> depth_tile) & 1)) continue;
            unsigned char const *values_row = frame.values_shared + (depth_tile * 16 + column) * frame.value_stride;
            nk_u32_t values[4];
            uint4 const codes = *(uint4 const *)(values_row + group * 16);
            values[0] = codes.x, values[1] = codes.y, values[2] = codes.z, values[3] = codes.w;
            // Σ V over the panel's 64 slots of this depth column restores the weights' offset.
            nk_i32_t values_sum = 0;
#pragma unroll 4
            for (unsigned word = 0; word != 4; ++word)
                values_sum = nk_dot_i8x4_cdna3_(values[word], 0x01010101u, values_sum);
            values_sum += nk_shuffle_xor_i32_rocm_(values_sum, 16);
            values_sum += nk_shuffle_xor_i32_rocm_(values_sum, 32);
#pragma unroll 2
            for (unsigned tile = 0; tile != 2; ++tile) {
                if (!active[tile]) continue;
                nk_fui32_t sums[4] = {{0}, {0}, {0}, {0}};
                nk_attention_values_i8_cdna3_(sums, probabilities[tile][0], values);
#pragma unroll 4
                for (unsigned element = 0; element != 4; ++element)
                    output[tile][depth_tile][element].f = fmaf(
                        output[tile][depth_tile][element].f, row_corrections[tile][element],
                        (nk_f32_t)(nk_i32_t)((nk_u32_t)sums[element].i + 128u * values_sum));
            }
        }
        // Every read of the panel retires before the next one is staged over it.
        __syncthreads();
    }

    nk_attention_finish_cdna3_(&frame, output, row_max, row_sum, nk_attention_weight_unit_u8_cdna3_(),
                               arguments->output_scale, arguments, work);
}

/**
 *  @brief Every @c i8 work item of a launch, walked with a stride of the grid.
 *  @sa nk_attention_block_i8_cdna3_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_i8_cdna3_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_rocm_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_rocm_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x)
        nk_attention_block_i8_cdna3_(width, mask, arguments, &work, nk_attention_dynamic_shared_cdna3_());
}

/** Adds one 64-byte step of the widened depth of Sᵀ to @p tile_scores over the panel's position
 *  tiles, for each query tile the band lets see the panel. */
NUMKONG_DEVICE void nk_attention_step_scores_nvfp4_cdna3_(nk_attention_frame_cdna3_t const *frame, int const active[2],
                                                          unsigned step,
                                                          nk_u32_t const queries[2][nk_attention_steps_cdna3_k][8],
                                                          nk_fui32_t tile_scores[2][4][4]) {
    unsigned const lane = threadIdx.x & 63, group = lane >> 4, column = lane & 15;
#pragma unroll 4
    for (unsigned position_tile = 0; position_tile != 4; ++position_tile) {
        unsigned const position = (unsigned)nk_attention_slot_position_simt_(
            nk_attention_tile_slot_b16_cdna3_(position_tile, column));
        nk_u32_t keys[8];
        nk_attention_load_key_fragment_cdna3_(frame->keys_shared, position,
                                              step * frame->step_bytes + group * frame->step_words * 4,
                                              frame->row_bytes, frame->step_words, keys);
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile)
            if (active[tile])
                nk_attention_scores_f16_cdna3_(tile_scores[tile][position_tile], keys, queries[tile][step]);
    }
}

/** Scores both query tiles against the staged panel into @p tile_scores, scaled by the tensor
 *  scales and the softmax scale as a mantissa product and 3 powers of two. */
NUMKONG_DEVICE void nk_attention_chunk_scores_nvfp4_cdna3_(nk_attention_frame_cdna3_t const *frame, int const active[2],
                                                           nk_u32_t const queries[2][nk_attention_steps_cdna3_k][8],
                                                           nk_f32_t score_multiplier, nk_f32_t const score_powers[3],
                                                           nk_fui32_t tile_scores[2][4][4]) {
    nk_attention_clear_scores_cdna3_(tile_scores);
#pragma unroll nk_attention_steps_cdna3_k
    for (unsigned step = 0; step != nk_attention_steps_cdna3_k; ++step)
        if ((frame->step_mask >> step) & 1)
            nk_attention_step_scores_nvfp4_cdna3_(frame, active, step, queries, tile_scores);
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile) {
        nk_attention_scale_cdna3_(nk_cross_epilogue_f32_k, tile_scores[tile], score_multiplier);
#pragma unroll 4
        for (unsigned position_tile = 0; position_tile != 4; ++position_tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                tile_scores[tile][position_tile][element].f = nk_f32_scale_powers_simt_(
                    tile_scores[tile][position_tile][element].f, score_powers);
    }
}

/** Turns one query tile's scaled Sᵀ into the F16 weights of both P · V steps, masked where
 *  @p masked by the @p visible bits of this lane's row, folding the panel into the row statistics
 *  and returning the factor the output needs in @p correction. */
NUMKONG_DEVICE void nk_attention_softmax_nvfp4_cdna3_(nk_fui32_t tile_scores[4][4], int masked,
                                                      nk_u32_t const visible[2], nk_f32_t *row_max, nk_f32_t *row_sum,
                                                      nk_f32_t *correction, nk_u32_t probabilities[2][4]) {
    if (masked) nk_attention_mask_cdna3_(tile_scores, visible, 2);
    nk_f32_t const subtrahend = nk_attention_statistics_cdna3_(tile_scores, row_max, row_sum, correction);
#pragma unroll 2
    for (unsigned value_step = 0; value_step != 2; ++value_step) {
        nk_f32_t step_probabilities[16];
#pragma unroll 16
        for (unsigned index = 0; index != 16; ++index)
            step_probabilities[index] = nk_f32_exp2_rocm_(tile_scores[value_step * 2 + (index / 4 & 1)][index % 4].f -
                                                          subtrahend);
        nk_attention_weights_f16_cdna3_(step_probabilities, probabilities[value_step], row_sum);
    }
}

/** Rescales @p output by each tile's @p correction and adds P · V over the widened V panel at
 *  @p panel_position for each query tile the band lets see it. */
NUMKONG_DEVICE void nk_attention_panel_values_nvfp4_cdna3_(nk_attention_frame_cdna3_t const *frame, int const active[2],
                                                           nk_attention_work_t const *work, nk_size_t panel_position,
                                                           nk_f32_t const correction[2],
                                                           nk_u32_t const probabilities[2][2][4],
                                                           nk_fui32_t output[2][nk_attention_tiles_cdna3_k][4]) {
    unsigned const lane = threadIdx.x & 63, wave = threadIdx.x >> 6, group = lane >> 4, column = lane & 15;
    // This lane's 4 rows of P · V output take the corrections the lanes of those rows hold.
    nk_f32_t row_corrections[2][4];
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll 4
        for (unsigned element = 0; element != 4; ++element)
            row_corrections[tile][element] = nk_shuffle_f32_cdna3_(correction[tile], group * 4 + element);
#pragma unroll nk_attention_tiles_cdna3_k
    for (unsigned depth_tile = 0; depth_tile != nk_attention_tiles_cdna3_k; ++depth_tile) {
        if (!((frame->tile_mask >> depth_tile) & 1)) continue;
        nk_byte_t const *values_row = frame->values_shared + (depth_tile * 16 + column) * frame->value_stride;
        nk_u32_t values[2][4];
#pragma unroll 2
        for (unsigned value_step = 0; value_step != 2; ++value_step) {
            uint4 const halves = *(uint4 const *)(values_row + (value_step * 32 + group * 8) * 2);
            values[value_step][0] = halves.x, values[value_step][1] = halves.y;
            values[value_step][2] = halves.z, values[value_step][3] = halves.w;
        }
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile) {
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element)
                output[tile][depth_tile][element].f *= row_corrections[tile][element];
            if (active[tile]) {
                nk_attention_values_f16_cdna3_(output[tile][depth_tile], probabilities[tile][0], values[0]);
                nk_attention_values_f16_cdna3_(output[tile][depth_tile], probabilities[tile][1], values[1]);
                nk_attention_value_nans_nvfp4_cdna3_(
                    frame->values_shared, depth_tile, frame->value_stride, frame->band, frame->length, panel_position,
                    work, wave * nk_attention_wave_rows_cdna3_k + tile * 16 + group * 4, 4, output[tile][depth_tile]);
            }
        }
    }
}

/**
 *  @brief One NVFP4 work item on one block, on F16 MFMAs over Q, K and V widened exactly into the
 *      BF16 kernel's shared rows, with the tensor scales as a mantissa product and 3 powers of two.
 *  @sa nk_attention_block_bf16_cdna3_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_block_nvfp4_cdna3_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                    nk_attention_arguments_t const *arguments,
                                                    nk_attention_work_t const *work, nk_byte_t *shared) {

    nk_f32_t const negative_infinity = nk_attention_negative_infinity_simt_();
    // Sᵀ reads 64 bytes of the widened depth a step; the planes sit at the pack's own row bytes.
    unsigned const depth = (unsigned)arguments->depth;
    unsigned const codes_bytes = (unsigned)nk_attention_row_bytes_simt_(nk_nvfp4_k, depth);
    nk_attention_frame_cdna3_t const frame = nk_attention_frame_cdna3_(width, mask, 2, codes_bytes, 64, arguments, work,
                                                                       shared);
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)arguments->packed;
    nk_i32_t query_exponent, key_exponent;
    nk_f32_t const query_mantissa = nk_f32_split_simt_(
        arguments->query_tensor_scale ? *arguments->query_tensor_scale : 1.0f, &query_exponent);
    nk_f32_t const score_multiplier = arguments->scale2 * query_mantissa *
                                      nk_f32_split_simt_(header->key_tensor_scale, &key_exponent);
    nk_f32_t score_powers[3];
    nk_f32_split_powers_simt_(query_exponent + key_exponent, score_powers);
    nk_attention_stage_queries_nvfp4_cdna3_(arguments, work, frame.queries_shared, nk_attention_block_rows_k,
                                            frame.row_stride, frame.depth_padded);
    // Also retires the previous item's reads of every buffer this item refills.
    __syncthreads();

    nk_u32_t queries[2][nk_attention_steps_cdna3_k][8];
    nk_attention_load_queries_cdna3_(&frame, queries);
    // Every Q read retires before the first V lands on it.
    __syncthreads();

    nk_f32_t row_max[2] = {negative_infinity, negative_infinity}, row_sum[2] = {0, 0};
    nk_fui32_t output[2][nk_attention_tiles_cdna3_k][4];
#pragma unroll 2
    for (unsigned tile = 0; tile != 2; ++tile)
#pragma unroll nk_attention_tiles_cdna3_k
        for (unsigned depth_tile = 0; depth_tile != nk_attention_tiles_cdna3_k; ++depth_tile)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element) output[tile][depth_tile][element].u = 0;

    for (unsigned panel_index = frame.panel_first; panel_index < frame.panel_end; ++panel_index) {
        nk_size_t const panel_position = (nk_size_t)panel_index * nk_attention_panel_k;
        nk_attention_decode_keys_nvfp4_cdna3_(frame.keys_shared, frame.keys_plane, panel_position, nk_attention_panel_k,
                                              codes_bytes, frame.row_bytes, depth);
        nk_attention_decode_values_nvfp4_cdna3_(frame.values_shared, frame.values_plane, frame.positions_padded,
                                                panel_position, depth, frame.depth_padded, frame.value_stride);
        __syncthreads();

        int active[2], masked[2];
        nk_u32_t visible[2][2] = {{0, 0}, {0, 0}};
        nk_attention_coverage_cdna3_(&frame, work, panel_position, active, masked, visible);
        nk_fui32_t tile_scores[2][4][4];
        nk_attention_chunk_scores_nvfp4_cdna3_(&frame, active, queries, score_multiplier, score_powers, tile_scores);
        nk_u32_t probabilities[2][2][4];
        nk_f32_t correction[2] = {1.0f, 1.0f};
#pragma unroll 2
        for (unsigned tile = 0; tile != 2; ++tile)
            nk_attention_softmax_nvfp4_cdna3_(tile_scores[tile], masked[tile], visible[tile], &row_max[tile],
                                              &row_sum[tile], &correction[tile], probabilities[tile]);
        nk_attention_panel_values_nvfp4_cdna3_(&frame, active, work, panel_position, correction, probabilities, output);
        // Every read of the panel retires before the next one is staged over it.
        __syncthreads();
    }

    nk_attention_finish_cdna3_(&frame, output, row_max, row_sum, nk_attention_weight_unit_f16_cdna3_(),
                               header->value_tensor_scale, arguments, work);
}

/**
 *  @brief Every @c nvfp4 work item of a launch, walked with a stride of the grid.
 *  @sa nk_attention_block_nvfp4_cdna3_ for the parameters.
 */
NUMKONG_DEVICE void nk_attention_tile_nvfp4_cdna3_(nk_attention_width_t width, nk_attention_mask_t mask,
                                                   nk_attention_arguments_t const *arguments) {
    __shared__ nk_u64_t prefix[nk_attention_threads_k + 1];
    __shared__ nk_u64_t warp_totals[nk_attention_threads_k / 32];
    nk_attention_schedule_t schedule;
    if (!nk_attention_schedule_start_rocm_(arguments, &schedule, prefix, warp_totals)) return;
    nk_attention_work_t work;
    for (nk_size_t item = blockIdx.x; nk_attention_schedule_next_rocm_(&schedule, prefix, warp_totals, item, &work);
         item += gridDim.x)
        nk_attention_block_nvfp4_cdna3_(width, mask, arguments, &work, nk_attention_dynamic_shared_cdna3_());
}

/** The launch for BF16. */
NUMKONG_INLINE nk_status_t nk_attention_launch_bf16_cdna3_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, void const *queries,
    void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count,
    nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_size_t query_stride,
    nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_launch_cdna3_(narrow_kernel, wide_kernel, fallback_kernel, 2, queries, packed, output,
                                      log_sum_exp, head_count, key_value_head_count, depth, query_offsets,
                                      query_token_count, query_stride, output_stride, scale, 1.0f, 1.0f, keys_before,
                                      keys_after, tasks_begin, tasks_end, stream);
}

/** The launch for I8. */
NUMKONG_INLINE nk_status_t nk_attention_launch_i8_cdna3_(
    void const *narrow_kernel, void const *wide_kernel, void const *fallback_kernel, void const *queries,
    void const *packed, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count,
    nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_token_count, nk_size_t query_stride,
    nk_size_t output_stride, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_stream_t stream) {
    return nk_attention_launch_cdna3_(narrow_kernel, wide_kernel, fallback_kernel, 1, queries, packed, output,
                                      log_sum_exp, head_count, key_value_head_count, depth, query_offsets,
                                      query_token_count, query_stride, output_stride, scale, 1.0f, 1.0f, keys_before,
                                      keys_after, tasks_begin, tasks_end, stream);
}

#pragma endregion Tile

#if NUMKONG_TARGET_CDNA3
#if NUMKONG_FAMILY_ATTENTION

/** @ref nk_attention_pack_directory_rocm_ as the CDNA3 tier's kernel, which its packs launch. */
static __global__ void __launch_bounds__(nk_attention_threads_k, 1)
    nk_attention_pack_directory_cdna3_kernel_(unsigned char *packed, nk_size_t key_value_head_count, nk_size_t depth,
                                              nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                              nk_size_t segment_count, nk_size_t row_bytes, nk_size_t directory_bytes,
                                              nk_capability_t capability) {
    nk_attention_pack_directory_rocm_(packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                      row_bytes, directory_bytes, capability);
}

#pragma region Instantiations

#if NUMKONG_DTYPE_BF16
nk_define_attention_pack_size_simt_(bf16, cdna3)
nk_define_attention_packed_shape_rocm_(bf16, cdna3)
nk_define_attention_pack_rocm_(bf16, cdna3, bf16)
nk_define_attention_append_rocm_(bf16, cdna3, bf16)
nk_define_attention_packed_simt_(bf16, cdna3, rocm)
nk_define_attention_backward_rocm_(bf16, cdna3, bf16)
#endif

#if NUMKONG_DTYPE_I8
nk_define_attention_pack_size_simt_(i8, cdna3)
nk_define_attention_packed_shape_rocm_(i8, cdna3)
nk_define_attention_pack_rocm_(i8, cdna3, i8)
nk_define_attention_append_rocm_(i8, cdna3, i8)
nk_define_attention_packed_simt_(i8, cdna3, rocm)
#endif
#if NUMKONG_DTYPE_NVFP4
nk_define_attention_pack_size_simt_(nvfp4, cdna3)
nk_define_attention_packed_shape_rocm_(nvfp4, cdna3)
nk_define_attention_pack_rocm_(nvfp4, cdna3, nvfp4)
nk_define_attention_append_rocm_(nvfp4, cdna3, nvfp4)
nk_define_attention_packed_scaled_simt_(nvfp4, cdna3, rocm, nk_attention_launch_nvfp4_cdna3_)
#endif

#pragma endregion Instantiations
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_CDNA3

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ROCM_CDNA3_
#endif // NUMKONG_ARCH_ROCM_
#endif // NUMKONG_ATTENTION_CDNA3_CUH
