/**
 *  @file include/numkong/attention/sme.h
 *  @author Ash Vardanian
 *  @date July 8, 2026
 *  @brief Arm SME ragged attention backend.
 *
 *  @sa c/numkong/attention.h
 *
 *  FlashAttention-style panel sweep on the SME outer-product engine, mirroring the @c sapphireamx
 *  skeleton with the shared packed header, segment directory, base-2 streaming softmax, and
 *  [tasks_begin, tasks_end) windows — but restructured around three Arm-specific properties
 *  measured on Apple M5.
 *
 *  Streaming mode is entered once per public call and never left: matrix work runs as widening MOPA
 *  outer products into ZA32 tiles, and the softmax stays on the streaming SVE vector unit, so there
 *  are no SMSTART/SMSTOP round-trips and no NEON excursions inside the hot loop.
 *
 *  ZA slices move in both directions: vertical reads give a free transpose, so the score panel is
 *  stored position-major with one query per lane — the running maximum, corrections, weight sums,
 *  output rescaling, and normalization are all plain lane-parallel vector ops with no horizontal
 *  reductions or per-row scalar broadcasts anywhere in the pipeline.
 *
 *  Probabilities cross from F32 scores to MOPA-ready pair-interleaved BF16 operands in registers,
 *  round + @c TRN2, replacing the AMX tile-loader's mandatory memory round-trip with a single
 *  in-register shuffle per position pair.
 *
 *  ZA tile roles per stage (SVL = 512: four 16×16 F32 tiles):
 *
 *  - Q staging & output transpose: ZA0 horizontal-write / vertical-read (pair interleave)
 *  - Q × Kᵀ scores: ZA0-ZA3 = (two query row-tiles) × (two K position-tiles)
 *  - P × V: ZA0-ZA3 = (two probability row-tiles) × (two V channel-tiles)
 *
 *  Widening MOPA keeps every reduction in F32 accumulators: the non-widening ZA16 forms measure ~2×
 *  faster but lose ~12% relative accuracy on signed depth-256 reductions, which fails the family's
 *  F32-accumulator contract.
 *
 *  F16 and NVFP4 run the same sweep on widening F16 MOPAs with F16 weights. NVFP4 elements times
 *  their UE4M3 block scales are exact F16 tiles; both tensor scales fold into the score multiplier
 *  and the value one into the normalization.
 *
 *  The MX formats run the BF16 sweep over rebased planes, exact in BF16, with the plane-exponent
 *  table after them. Each query block rebases by its own largest block exponent. A block whose
 *  planes are raw, whose exponents span past the window, or whose score multiplier is not a normal
 *  F32 is skipped in streaming mode and recomputed after it by the serial exact helpers.
 */
#ifndef NUMKONG_ATTENTION_SME_H
#define NUMKONG_ATTENTION_SME_H

#if NUMKONG_ARCH_ARM64_
#if NUMKONG_ARCH_ARM64_SME_

#include <arm_sme.h> // `svfloat32_t`

#include "numkong/types.h"            // `nk_i8_t`
#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`, `nk_attention_pack_directory_`
#include "numkong/dots/sme.h"         // `nk_sme_zero_za32_tile_0_k` and the ZA transpose pack idiom
#include "numkong/each/sme.h"         // `nk_exp2_f32x_sme_`, `nk_exp2_polynomial_f16x_sme_`, `nk_exp2_u8_i32x_sme_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("sme"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("+sme")
#endif

enum {

    /** KV panel width in positions; the position-major F32 score panel (64
     *  KB) stays L2-resident. */
    nk_attention_panel_sme_k = 512,

    /** Widest head this backend handles in tiles; larger heads route to the serial kernel. */
    nk_attention_max_depth_sme_k = 256,

    /** Widest ZA32 tile dimension the stack scratch is sized for (SVL ≤ 512); larger
     *  routes to serial. */
    nk_attention_max_tile_sme_k = 16,

    /** Query rows of a backward block, eight double row-tiles at the widest tile: dV and dK of a
     *  key tile sum over all of them in ZA before one drain, and two vectors of F32 rows fit it up
     *  to 2048-bit vectors. */
    nk_attention_backward_rows_sme_k = 8 * nk_attention_max_tile_sme_k,
};

/** Rounds two F32 weight vectors to BF16 and interleaves them pair-wise in one @c TRN2: lane <tt>2i</tt>
 *  gets <tt>even[i]</tt>, lane <tt>2i + 1</tt> gets <tt>odd[i]</tt> — the exact widening-BFMOPA operand layout,
 *  produced without any memory round-trip. */
NUMKONG_INLINE svuint16_t nk_attention_bf16_pair_sme_(svfloat32_t even_f32x, svfloat32_t odd_f32x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svuint32_t even_u32x = svreinterpret_u32_f32(even_f32x);
    svuint32_t odd_u32x = svreinterpret_u32_f32(odd_f32x);
    // Round half up: the weights are positive finite and already carry ~1e-3 polynomial
    // error, so the sub-ULP tie direction of round-to-nearest-even buys nothing here.
    even_u32x = svadd_n_u32_x(predicate_all_b32x, even_u32x, 0x8000);
    odd_u32x = svadd_n_u32_x(predicate_all_b32x, odd_u32x, 0x8000);
    return svtrn2_u16(svreinterpret_u16_u32(even_u32x), svreinterpret_u16_u32(odd_u32x));
}

/** The F16 twin of @c nk_attention_bf16_pair_sme_, rounding to nearest even. */
NUMKONG_INLINE svuint16_t nk_attention_f16_pair_sme_(svfloat32_t even_f32x, svfloat32_t odd_f32x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    return svreinterpret_u16_f16(
        svcvtnt_f16_f32_m(svcvt_f16_f32_x(predicate_all_b32x, even_f32x), predicate_all_b32x, odd_f32x));
}

/** Lanes whose visible key range <tt>[key_begins, key_ends)</tt> contains @p position. */
NUMKONG_INLINE svbool_t nk_attention_visible_sme_(svuint32_t key_begins_u32x, svuint32_t key_ends_u32x,
                                                  nk_size_t position) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    return svand_b_z(predicate_all_b32x, svcmple_n_u32(predicate_all_b32x, key_begins_u32x, (uint32_t)position),
                     svcmpgt_n_u32(predicate_all_b32x, key_ends_u32x, (uint32_t)position));
}

/** Interleaves the leading quarters of four rows of bytes into 32-bit quads, the SMOPA layout. */
NUMKONG_INLINE svuint8_t nk_interleave_quads_u8x_sme_(svuint8_t first_u8x, svuint8_t second_u8x, svuint8_t third_u8x,
                                                      svuint8_t fourth_u8x) NUMKONG_STREAMING_ {
    svuint16_t first_pairs_u16x = svreinterpret_u16_u8(svzip1_u8(first_u8x, second_u8x));
    svuint16_t second_pairs_u16x = svreinterpret_u16_u8(svzip1_u8(third_u8x, fourth_u8x));
    return svreinterpret_u8_u16(svzip1_u16(first_pairs_u16x, second_pairs_u16x));
}

/** Widens E4M3 bytes to their exact BF16 representations: every E4M3 value (3-bit mantissa, ±448
 *  range) is exactly representable in BF16, so the F16 hop through the @c dots converter and the
 *  final narrowing round are lossless. */
NUMKONG_INLINE svuint16_t nk_attention_e4m3_to_bf16_sme_(svbool_t predicate_b16x,
                                                         svuint8_t bytes_u8x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svfloat16_t const halves_f16x = nk_e4m3x_to_f16x_sme_streaming_(predicate_b16x, bytes_u8x);
    svfloat32_t const even_f32x = svcvt_f32_f16_x(predicate_all_b32x, halves_f16x);
    svfloat32_t const odd_f32x = svcvt_f32_f16_x(
        predicate_all_b32x,
        svreinterpret_f16_u32(svlsr_n_u32_x(predicate_all_b32x, svreinterpret_u32_f16(halves_f16x), 16)));
    return nk_attention_bf16_pair_sme_(even_f32x, odd_f32x);
}

/** Bytes of a pack of 16-bit planes, positions padded to one vector of them. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_b16_sme_(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, nk_cntw_sme_());
    return nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, nk_cnth_sme_(),
                                    depth_padded * sizeof(nk_u16_t));
}

/** Bytes per slot position of an NVFP4 plane: a byte code per padded dimension, then F16 block
 *  scales, two bytes per block for keys and per channel tile's blocks for values, whichever is
 *  more; @p tile_dimension is the streaming vector's 32-bit lanes. */
NUMKONG_INLINE nk_size_t nk_attention_unit_bytes_nvfp4_sme_(nk_size_t depth,
                                                            nk_size_t tile_dimension) NUMKONG_STREAMABLE_ {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const key_blocks = depth / 16,
                    value_blocks = depth_padded / tile_dimension * nk_size_divide_round_up_(tile_dimension, 16);
    return depth_padded + (key_blocks > value_blocks ? key_blocks : value_blocks);
}

/** Writes per block one scale byte per position of the tile, positions from @p lane_begin up to
 *  @p lane_end, from rows of @p blocks bytes @p scales_stride apart, through the ZA0.B transpose:
 *  horizontal slice loads per position, vertical slice stores per block. */
NUMKONG_INLINE void nk_attention_write_key_scales_sme_(nk_u8_t const *scales, nk_size_t scales_stride,
                                                       nk_size_t lane_begin, nk_size_t lane_end, nk_size_t blocks,
                                                       nk_u8_t *tile_scales) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_bytes = svcntb();
    svbool_t const fresh_b8x = svbic_b_z(svptrue_b8(), svwhilelt_b8_u64(0u, lane_end),
                                         svwhilelt_b8_u64(0u, lane_begin));
    for (nk_size_t block_first = 0; block_first < blocks; block_first += vector_bytes) {
        svbool_t const blocks_b8x = svwhilelt_b8_u64(block_first, blocks);
        for (nk_size_t lane = lane_begin; lane < lane_end; lane++)
            svld1_hor_za8(0, (uint32_t)lane, blocks_b8x, scales + (lane - lane_begin) * scales_stride + block_first);
        nk_size_t const block_end = nk_min_of_two(blocks, block_first + vector_bytes);
        for (nk_size_t block = block_first; block < block_end; block++)
            svst1_ver_za8(0, (uint32_t)(block - block_first), fresh_b8x, tile_scales + block * tile_dimension);
    }
}

/** Writes the NVFP4 key rows of positions @p position_begin up to @p position_end, whose codes and
 *  scales sit @p codes_stride and @p scales_stride bytes apart, into their tile of a plane: byte
 *  codes pair-interleaved through the ZA0.H transpose, as @c nk_pack_fp4_codes_sme_ lays them, then
 *  per block one raw UE4M3 scale byte per position. Other positions keep their bytes. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_write_keys_nvfp4_sme_streaming_(
    nk_u8_t const *codes, nk_size_t codes_stride, nk_u8_t const *scales, nk_size_t scales_stride,
    nk_size_t position_begin, nk_size_t position_end, nk_size_t depth, nk_u8_t *keys_plane) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), vector_bytes = svcntb();
    nk_size_t const depth_pairs = nk_size_round_up_to_multiple_(depth, tile_dimension) / 2, blocks = depth / 16;
    nk_size_t const tile_bytes = tile_dimension * nk_attention_unit_bytes_nvfp4_sme_(depth, tile_dimension);
    nk_size_t const position_start = position_begin - position_begin % tile_dimension;
    nk_size_t const lane_begin = position_begin - position_start, lane_end = position_end - position_start;
    svbool_t const predicate_all_b8x = svptrue_b8(), predicate_all_b16x = svptrue_b16();
    svbool_t const fresh_b16x = svbic_b_z(predicate_all_b16x, svwhilelt_b16_u64(0u, lane_end),
                                          svwhilelt_b16_u64(0u, lane_begin));
    nk_u8_t *tile_codes = keys_plane + position_start / tile_dimension * tile_bytes;
    nk_u8_t *tile_scales = tile_codes + depth_pairs * vector_elements;
    for (nk_size_t dims = 0; dims < depth; dims += vector_bytes) {
        nk_size_t const count = depth - dims < vector_bytes ? depth - dims : vector_bytes;
        svzero_mask_za(nk_sme_zero_za16_tile_0_k);
        for (nk_size_t lane = lane_begin; lane < lane_end; lane++) {
            svuint8_t const pairs_u8x = svld1_u8(svwhilelt_b8_u64(0u, count / 2),
                                                 codes + (lane - lane_begin) * codes_stride + dims / 2);
            svuint8_t const codes_u8x = svzip1_u8(svand_n_u8_x(predicate_all_b8x, pairs_u8x, 0x0F),
                                                  svlsr_n_u8_x(predicate_all_b8x, pairs_u8x, 4));
            svwrite_hor_za16_u16_m(0, (uint32_t)lane, predicate_all_b16x, svreinterpret_u16_u8(codes_u8x));
        }
        for (nk_size_t step = 0; step < count / 2; step++)
            svst1_ver_za16(0, (uint32_t)step, fresh_b16x, tile_codes + (dims / 2 + step) * vector_elements);
    }
    nk_attention_write_key_scales_sme_(scales, scales_stride, lane_begin, lane_end, blocks, tile_scales);
}

/** Writes the NVFP4 value rows of positions @p position_begin up to @p position_end into a plane of
 *  @p positions_padded positions: per channel tile, each position pair's byte codes through one
 *  @c ZIP1, as @c nk_attention_write_values_b16_sme_streaming_ lays F16 ones, then per pair two
 *  bytes per block of the tile, the even position's raw UE4M3 scale byte, then the odd one's. */
NUMKONG_OUTLINED void nk_attention_write_values_nvfp4_sme_streaming_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                                     nk_u8_t const *scales, nk_size_t scales_stride,
                                                                     nk_size_t position_begin, nk_size_t position_end,
                                                                     nk_size_t depth, nk_size_t positions_padded,
                                                                     nk_u8_t *values_plane) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const value_blocks = nk_size_divide_round_up_(tile_dimension, 16), pairs = positions_padded / 2;
    nk_size_t const tile_bytes = pairs * (vector_elements + 2 * value_blocks);
    svbool_t const predicate_all_b8x = svptrue_b8(), elements_b8x = svwhilelt_b8_u64(0u, vector_elements);
    svuint8_t const parities_u8x = svand_n_u8_x(predicate_all_b8x, svindex_u8(0, 1), 1);
    for (nk_size_t channel_start = 0; channel_start < depth_padded; channel_start += tile_dimension) {
        nk_size_t const channels = depth - channel_start < tile_dimension ? depth - channel_start : tile_dimension;
        svbool_t const pairs_b8x = svwhilelt_b8_u64(0u, channels / 2);
        svbool_t const blocks_b8x = svwhilelt_b8_u64(0u, nk_size_divide_round_up_(channels, 16));
        svbool_t const block_pairs_b8x = svwhilelt_b8_u64(0u, 2 * nk_size_divide_round_up_(channels, 16));
        nk_u8_t *tile_codes = values_plane + channel_start / tile_dimension * tile_bytes;
        nk_u8_t *tile_scales = tile_codes + pairs * vector_elements;
        for (nk_size_t position_even = position_begin - position_begin % 2; position_even < position_end;
             position_even += 2) {
            nk_size_t const lanes_begin = nk_max_of_two(position_even, position_begin) - position_even;
            nk_size_t const lanes_end = nk_min_of_two(position_even + 2, position_end) - position_even;
            // A partner outside the range reloads one inside it; the mask keeps it out of the store
            nk_size_t const even_row = position_even + lanes_begin - position_begin,
                            odd_row = position_even + lanes_end - 1 - position_begin;
            svbool_t const fresh_b8x = svand_b_z(predicate_all_b8x,
                                                 svcmpge_n_u8(predicate_all_b8x, parities_u8x, (nk_u8_t)lanes_begin),
                                                 svcmplt_n_u8(predicate_all_b8x, parities_u8x, (nk_u8_t)lanes_end));
            svuint8_t const even_pairs_u8x = svld1_u8(pairs_b8x, codes + even_row * codes_stride + channel_start / 2);
            svuint8_t const odd_pairs_u8x = svld1_u8(pairs_b8x, codes + odd_row * codes_stride + channel_start / 2);
            svuint8_t const even_u8x = svzip1_u8(svand_n_u8_x(predicate_all_b8x, even_pairs_u8x, 0x0F),
                                                 svlsr_n_u8_x(predicate_all_b8x, even_pairs_u8x, 4));
            svuint8_t const odd_u8x = svzip1_u8(svand_n_u8_x(predicate_all_b8x, odd_pairs_u8x, 0x0F),
                                                svlsr_n_u8_x(predicate_all_b8x, odd_pairs_u8x, 4));
            svst1_u8(svand_b_z(predicate_all_b8x, elements_b8x, fresh_b8x),
                     tile_codes + position_even / 2 * vector_elements, svzip1_u8(even_u8x, odd_u8x));
            svuint8_t const even_scales_u8x = svld1_u8(blocks_b8x,
                                                       scales + even_row * scales_stride + channel_start / 16);
            svuint8_t const odd_scales_u8x = svld1_u8(blocks_b8x,
                                                      scales + odd_row * scales_stride + channel_start / 16);
            svst1_u8(svand_b_z(predicate_all_b8x, block_pairs_b8x, fresh_b8x),
                     tile_scales + position_even / 2 * value_blocks * 2, svzip1_u8(even_scales_u8x, odd_scales_u8x));
        }
    }
}

/**
 *  @brief Streaming pack core for 16-bit K/V planes.
 *
 *  K becomes pair-interleaved MOPA operand vectors <tt>[position_tile][depth_pair]</tt> through the
 *  ZA0 horizontal-write / vertical-read transpose (the @c dots packer idiom); V becomes
 *  transposed pair-interleaved vectors <tt>[channel_tile][position_pair]</tt> through one @c ZIP1 per
 *  position pair, so P × V runs as outer products over positions. Rows beyond the segment and
 *  channels beyond the head are zero-filled by the predicated loads and the ZA0 pre-zeroing.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_pack_b16_sme_streaming_(    //
    void const *keys, void const *values, nk_size_t element_bytes,             //
    nk_size_t key_value_head_count,                                            //
    nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, //
    nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,     //
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2;
    int const widened = element_bytes != sizeof(nk_u16_t);

    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    svbool_t const predicate_all_b32x = svptrue_b32();

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, vector_elements,
                depth_padded * sizeof(nk_u16_t));
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), vector_elements);
        nk_size_t const plane_bytes = position_count_padded * depth_padded * sizeof(nk_u16_t);
        nk_u16_t *keys_plane = (nk_u16_t *)(payload_base + payload_offset + key_value_head_idx * plane_bytes);
        nk_u16_t *values_plane = (nk_u16_t *)(payload_base + payload_offset +
                                              (key_value_head_count + key_value_head_idx) * plane_bytes);

        // K: pair-interleave each position tile via the ZA0 transpose; fully padded tiles
        // still run and store the zeros the score stage expects.
        for (nk_size_t position_tile_idx = 0; position_tile_idx < position_count_padded / tile_dimension;
             position_tile_idx++) {
            nk_size_t const position_start = position_tile_idx * tile_dimension;
            nk_size_t const rows_to_pack = (position_start + tile_dimension <= position_count) ? tile_dimension
                                           : (position_start < position_count) ? position_count - position_start
                                                                               : 0;
            char const *source = (char const *)keys + (position_first + position_start) * key_stride +
                                 key_value_head_idx * depth * element_bytes;
            svbool_t const row_predicate_b32x = svwhilelt_b32_u64(0u, rows_to_pack);
            nk_u16_t *tile_output = keys_plane + position_tile_idx * depth_pairs * vector_elements;
            for (nk_size_t step = 0; step < depth_pairs; step++) {
                nk_size_t const slice = step % tile_dimension;
                if (slice == 0)
                    for (nk_size_t row_in_tile = 0; row_in_tile < rows_to_pack; row_in_tile++) {
                        char const *row = source + row_in_tile * key_stride + 2 * step * element_bytes;
                        svbool_t const depth_predicate_b16x = svwhilelt_b16_u64(2 * step, depth);
                        svuint16_t const row_u16x =
                            widened ? nk_attention_e4m3_to_bf16_sme_(
                                          depth_predicate_b16x,
                                          svld1_u8(svwhilelt_b8_u64(2 * step,
                                                                    nk_min_of_two(depth, 2 * step + vector_elements)),
                                                   (nk_u8_t const *)row))
                                    : svld1_u16(depth_predicate_b16x, (nk_u16_t const *)row);
                        svwrite_hor_za32_u32_m(0, (uint32_t)row_in_tile, predicate_all_b32x,
                                               svreinterpret_u32_u16(row_u16x));
                    }
                svuint16_t const packed_u16x = svreinterpret_u16_u32(
                    svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, (uint32_t)slice));
                svst1_u16(svptrue_b16(), tile_output + step * vector_elements, packed_u16x);
            }
        }

        // V: one ZIP1 turns two position rows of a channel tile into the pair-interleaved
        // MOPA operand; dead positions and channels arrive as zeros from the predicates.
        for (nk_size_t channel_tile_idx = 0; channel_tile_idx < depth_padded / tile_dimension; channel_tile_idx++) {
            nk_size_t const channel_start = channel_tile_idx * tile_dimension;
            char const *source = (char const *)values + position_first * value_stride +
                                 (key_value_head_idx * depth + channel_start) * element_bytes;
            nk_u16_t *tile_output = values_plane + channel_tile_idx * (position_count_padded / 2) * vector_elements;
            svbool_t const channel_predicate_b16x = svwhilelt_b16_u64(channel_start, depth);
            for (nk_size_t position_pair_idx = 0; position_pair_idx < position_count_padded / 2; position_pair_idx++) {
                nk_size_t const position_even = position_pair_idx * 2, position_odd = position_even + 1;
                char const *even_row = source + position_even * value_stride;
                char const *odd_row = source + position_odd * value_stride;
                svuint16_t even_u16x = svdup_u16(0), odd_u16x = svdup_u16(0);
                if (widened) {
                    svbool_t const channel_bytes_b8x = svwhilelt_b8_u64(channel_start, depth);
                    if (position_even < position_count)
                        even_u16x = nk_attention_e4m3_to_bf16_sme_(
                            channel_predicate_b16x, svld1_u8(channel_bytes_b8x, (nk_u8_t const *)even_row));
                    if (position_odd < position_count)
                        odd_u16x = nk_attention_e4m3_to_bf16_sme_(
                            channel_predicate_b16x, svld1_u8(channel_bytes_b8x, (nk_u8_t const *)odd_row));
                }
                else {
                    if (position_even < position_count)
                        even_u16x = svld1_u16(channel_predicate_b16x, (nk_u16_t const *)even_row);
                    if (position_odd < position_count)
                        odd_u16x = svld1_u16(channel_predicate_b16x, (nk_u16_t const *)odd_row);
                }
                svst1_u16(svptrue_b16(), tile_output + position_pair_idx * vector_elements,
                          svzip1_u16(even_u16x, odd_u16x));
            }
        }
    }
}

/** Writes the K rows of positions @p position_begin up to @p position_end, inside one position tile
 *  and @p row_stride bytes apart at @p rows, into a 16-bit K plane through the ZA0 transpose the
 *  pack uses; the store mask starts at @p position_begin, so the tile's earlier positions stay. */
__arm_new("za")
    NUMKONG_OUTLINED void nk_attention_write_keys_b16_sme_streaming_(nk_byte_t const *rows, nk_size_t row_stride,
                                                                     nk_size_t position_begin, nk_size_t position_end,
                                                                     nk_size_t depth, nk_size_t depth_padded,
                                                                     nk_u16_t *keys_plane) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), depth_pairs = depth_padded / 2;
    nk_size_t const position_start = position_begin - position_begin % tile_dimension;
    nk_size_t const lane_begin = position_begin - position_start, lane_end = position_end - position_start;
    svbool_t const fresh_b16x = svbic_b_z(svptrue_b16(), svwhilelt_b16_u64(0u, 2 * lane_end),
                                          svwhilelt_b16_u64(0u, 2 * lane_begin));
    nk_u16_t *tile_output = keys_plane + position_start / tile_dimension * depth_pairs * vector_elements;
    for (nk_size_t step = 0; step < depth_pairs; step++) {
        nk_size_t const slice = step % tile_dimension;
        if (slice == 0)
            for (nk_size_t lane = lane_begin; lane < lane_end; lane++)
                svwrite_hor_za32_u32_m(0, (uint32_t)lane, svptrue_b32(),
                                       svreinterpret_u32_u16(svld1_u16(
                                           svwhilelt_b16_u64(2 * step, depth),
                                           (nk_u16_t const *)(rows + (lane - lane_begin) * row_stride) + 2 * step)));
        svuint16_t const packed_u16x = svreinterpret_u16_u32(
            svread_ver_za32_u32_m(svdup_u32(0), svptrue_b32(), 0, (uint32_t)slice));
        svst1_u16(fresh_b16x, tile_output + step * vector_elements, packed_u16x);
    }
}

/** Writes the V rows of positions @p position_begin up to @p position_end, @p row_stride bytes
 *  apart at @p rows, into a 16-bit V plane of @p positions_padded positions, one @c ZIP1 per
 *  position pair as the pack lays them; each pair's store mask starts at @p position_begin, so an
 *  earlier partner stays. */
NUMKONG_OUTLINED void nk_attention_write_values_b16_sme_streaming_(nk_byte_t const *rows, nk_size_t row_stride,
                                                                   nk_size_t position_begin, nk_size_t position_end,
                                                                   nk_size_t depth, nk_size_t depth_padded,
                                                                   nk_size_t positions_padded,
                                                                   nk_u16_t *values_plane) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth();
    svuint16_t const parities_u16x = svand_n_u16_x(svptrue_b16(), svindex_u16(0, 1), 1);
    for (nk_size_t channel_start = 0; channel_start < depth_padded; channel_start += tile_dimension) {
        svbool_t const channel_predicate_b16x = svwhilelt_b16_u64(channel_start, depth);
        nk_u16_t *tile_output = values_plane +
                                channel_start / tile_dimension * (positions_padded / 2) * vector_elements;
        for (nk_size_t position_even = position_begin - position_begin % 2; position_even < position_end;
             position_even += 2) {
            nk_size_t const lanes_begin = nk_max_of_two(position_even, position_begin) - position_even;
            nk_size_t const lanes_end = nk_min_of_two(position_even + 2, position_end) - position_even;
            // A partner outside the range reloads one inside it; the mask keeps it out of the store
            nk_byte_t const *even_row = rows + (position_even + lanes_begin - position_begin) * row_stride;
            nk_byte_t const *odd_row = rows + (position_even + lanes_end - 1 - position_begin) * row_stride;
            svbool_t const fresh_b16x = svand_b_z(svptrue_b16(),
                                                  svcmpge_n_u16(svptrue_b16(), parities_u16x, (nk_u16_t)lanes_begin),
                                                  svcmplt_n_u16(svptrue_b16(), parities_u16x, (nk_u16_t)lanes_end));
            svuint16_t const even_u16x = svld1_u16(channel_predicate_b16x, (nk_u16_t const *)even_row + channel_start);
            svuint16_t const odd_u16x = svld1_u16(channel_predicate_b16x, (nk_u16_t const *)odd_row + channel_start);
            svst1_u16(fresh_b16x, tile_output + position_even / 2 * vector_elements, svzip1_u16(even_u16x, odd_u16x));
        }
    }
}

/** @c nk_attention_write_keys_b16_sme_streaming_ for I8 planes, four lanes per position. */
__arm_new("za")
    NUMKONG_OUTLINED void nk_attention_write_keys_i8_sme_streaming_(nk_byte_t const *rows, nk_size_t row_stride,
                                                                    nk_size_t position_begin, nk_size_t position_end,
                                                                    nk_size_t depth, nk_size_t depth_padded,
                                                                    nk_u8_t *keys_plane) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_bytes = svcntb(), depth_quads = depth_padded / 4;
    nk_size_t const position_start = position_begin - position_begin % tile_dimension;
    nk_size_t const lane_begin = position_begin - position_start, lane_end = position_end - position_start;
    svbool_t const fresh_b8x = svbic_b_z(svptrue_b8(), svwhilelt_b8_u64(0u, 4 * lane_end),
                                         svwhilelt_b8_u64(0u, 4 * lane_begin));
    nk_u8_t *tile_output = keys_plane + position_start / tile_dimension * depth_quads * vector_bytes;
    for (nk_size_t step = 0; step < depth_quads; step++) {
        nk_size_t const slice = step % tile_dimension;
        if (slice == 0)
            for (nk_size_t lane = lane_begin; lane < lane_end; lane++)
                svwrite_hor_za32_u32_m(0, (uint32_t)lane, svptrue_b32(),
                                       svreinterpret_u32_u8(svld1_u8(
                                           svwhilelt_b8_u64(4 * step, depth),
                                           (nk_u8_t const *)(rows + (lane - lane_begin) * row_stride) + 4 * step)));
        svuint8_t const packed_u8x = svreinterpret_u8_u32(
            svread_ver_za32_u32_m(svdup_u32(0), svptrue_b32(), 0, (uint32_t)slice));
        svst1_u8(fresh_b8x, tile_output + step * vector_bytes, packed_u8x);
    }
}

/** I8 @c nk_attention_write_values_b16_sme_streaming_: a two-level @c ZIP1 per position quad. */
NUMKONG_OUTLINED void nk_attention_write_values_i8_sme_streaming_(nk_byte_t const *rows, nk_size_t row_stride,
                                                                  nk_size_t position_begin, nk_size_t position_end,
                                                                  nk_size_t depth, nk_size_t depth_padded,
                                                                  nk_size_t positions_padded,
                                                                  nk_u8_t *values_plane) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_bytes = svcntb();
    svuint8_t const quarters_u8x = svand_n_u8_x(svptrue_b8(), svindex_u8(0, 1), 3);
    for (nk_size_t channel_start = 0; channel_start < depth_padded; channel_start += tile_dimension) {
        svbool_t const channel_predicate_b8x = svwhilelt_b8_u64(channel_start, depth);
        nk_u8_t *tile_output = values_plane + channel_start / tile_dimension * (positions_padded / 4) * vector_bytes;
        for (nk_size_t position_base = position_begin - position_begin % 4; position_base < position_end;
             position_base += 4) {
            nk_size_t const lanes_begin = nk_max_of_two(position_base, position_begin) - position_base;
            nk_size_t const lanes_end = nk_min_of_two(position_base + 4, position_end) - position_base;
            nk_byte_t const *quad_rows = rows + (position_base - position_begin) * row_stride;
            // Partners outside the range reload one inside it; the mask keeps them out of the store
            nk_u8_t const *first_row = quad_rows + lanes_begin * row_stride + channel_start;
            nk_u8_t const *second_row = quad_rows +
                                        nk_max_of_two(nk_min_of_two(1, lanes_end - 1), lanes_begin) * row_stride +
                                        channel_start;
            nk_u8_t const *third_row = quad_rows +
                                       nk_max_of_two(nk_min_of_two(2, lanes_end - 1), lanes_begin) * row_stride +
                                       channel_start;
            nk_u8_t const *fourth_row = quad_rows + (lanes_end - 1) * row_stride + channel_start;
            svbool_t const fresh_b8x = svand_b_z(svptrue_b8(),
                                                 svcmpge_n_u8(svptrue_b8(), quarters_u8x, (nk_u8_t)lanes_begin),
                                                 svcmplt_n_u8(svptrue_b8(), quarters_u8x, (nk_u8_t)lanes_end));
            svuint8_t const packed_u8x = nk_interleave_quads_u8x_sme_(
                svld1_u8(channel_predicate_b8x, first_row), svld1_u8(channel_predicate_b8x, second_row),
                svld1_u8(channel_predicate_b8x, third_row), svld1_u8(channel_predicate_b8x, fourth_row));
            svst1_u8(fresh_b8x, tile_output + position_base / 4 * vector_bytes, packed_u8x);
        }
    }
}

/** Widens @p rows E4M3 rows of @p depth bytes, @p stride bytes apart, into BF16 rows
 *  @p depth_padded apart at @p staged, as the pack widens them. */
NUMKONG_OUTLINED void nk_attention_stage_rows_e4m3_sme_streaming_(nk_u8_t const *source, nk_size_t stride,
                                                                  nk_size_t rows, nk_size_t depth,
                                                                  nk_size_t depth_padded,
                                                                  nk_u16_t *staged) NUMKONG_STREAMING_ {
    nk_size_t const vector_elements = svcnth();
    for (nk_size_t row_index = 0; row_index < rows; row_index++)
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index += vector_elements) {
            svbool_t const channels_b16x = svwhilelt_b16_u64(channel_index, depth);
            svuint16_t const row_u16x = nk_attention_e4m3_to_bf16_sme_(
                channels_b16x,
                svld1_u8(svwhilelt_b8_u64(channel_index, nk_min_of_two(depth, channel_index + vector_elements)),
                         source + row_index * stride + channel_index));
            svst1_u16(channels_b16x, staged + row_index * depth_padded + channel_index, row_u16x);
        }
}

/** Zeroes ZA and accumulates the 2×2 widening BFMOPA scores of the staged query row-tiles at
 *  @p queries_low and @p queries_high against the key position-tiles at @p keys_low and
 *  @p keys_high, over @p depth_pairs pair-interleaved steps. */
NUMKONG_INLINE void nk_attention_scores_bf16_sme_streaming_(nk_u16_t const *queries_low, nk_u16_t const *queries_high,
                                                            nk_u16_t const *keys_low, nk_u16_t const *keys_high,
                                                            nk_size_t depth_pairs) NUMKONG_STREAMING_
    __arm_inout("za") {
    nk_size_t const vector_elements = svcnth();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svzero_za();
    for (nk_size_t depth_pair_idx = 0; depth_pair_idx < depth_pairs; depth_pair_idx++) {
        nk_size_t const step_offset = depth_pair_idx * vector_elements;
        svbfloat16_t const queries_low_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, queries_low + step_offset));
        svbfloat16_t const queries_high_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, queries_high + step_offset));
        svbfloat16_t const keys_low_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, keys_low + step_offset));
        svbfloat16_t const keys_high_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, keys_high + step_offset));
        svmopa_za32_bf16_m(0, predicate_all_b16x, predicate_all_b16x, queries_low_bf16x, keys_low_bf16x);
        svmopa_za32_bf16_m(1, predicate_all_b16x, predicate_all_b16x, queries_low_bf16x, keys_high_bf16x);
        svmopa_za32_bf16_m(2, predicate_all_b16x, predicate_all_b16x, queries_high_bf16x, keys_low_bf16x);
        svmopa_za32_bf16_m(3, predicate_all_b16x, predicate_all_b16x, queries_high_bf16x, keys_high_bf16x);
    }
}

/** The F16 twin of @c nk_attention_scores_bf16_sme_streaming_. */
NUMKONG_INLINE void nk_attention_scores_f16_sme_streaming_(nk_u16_t const *queries_low, nk_u16_t const *queries_high,
                                                           nk_u16_t const *keys_low, nk_u16_t const *keys_high,
                                                           nk_size_t depth_pairs) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const vector_elements = svcnth();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svzero_za();
    for (nk_size_t depth_pair_idx = 0; depth_pair_idx < depth_pairs; depth_pair_idx++) {
        nk_size_t const step_offset = depth_pair_idx * vector_elements;
        svfloat16_t const queries_low_f16x = svreinterpret_f16_u16(
            svld1_u16(predicate_all_b16x, queries_low + step_offset));
        svfloat16_t const queries_high_f16x = svreinterpret_f16_u16(
            svld1_u16(predicate_all_b16x, queries_high + step_offset));
        svfloat16_t const keys_low_f16x = svreinterpret_f16_u16(svld1_u16(predicate_all_b16x, keys_low + step_offset));
        svfloat16_t const keys_high_f16x = svreinterpret_f16_u16(
            svld1_u16(predicate_all_b16x, keys_high + step_offset));
        svmopa_za32_f16_m(0, predicate_all_b16x, predicate_all_b16x, queries_low_f16x, keys_low_f16x);
        svmopa_za32_f16_m(1, predicate_all_b16x, predicate_all_b16x, queries_low_f16x, keys_high_f16x);
        svmopa_za32_f16_m(2, predicate_all_b16x, predicate_all_b16x, queries_high_f16x, keys_low_f16x);
        svmopa_za32_f16_m(3, predicate_all_b16x, predicate_all_b16x, queries_high_f16x, keys_high_f16x);
    }
}

/** Drains the 2×2 score tiles of the chunk at key @p first_position into @p chunk_scores,
 *  position-major with one query per lane, folding the scores of its first @p chunk_length
 *  positions into the panel maxima, hidden keys excluded when @p panel_masked. Padded positions
 *  stay out of the maxima: a zero far above every real score would underflow all their weights. */
NUMKONG_INLINE void nk_attention_drain_scores_sme_streaming_(                                      //
    nk_f32_t *chunk_scores, nk_size_t first_position, nk_size_t chunk_length, int panel_masked,    //
    svuint32_t key_begins_low_u32x, svuint32_t key_begins_high_u32x, svuint32_t key_ends_low_u32x, //
    svuint32_t key_ends_high_u32x, svfloat32_t *panel_max_low_f32x,                                //
    svfloat32_t *panel_max_high_f32x) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), block_rows_capacity = 2 * tile_dimension;
    svbool_t const predicate_all_b32x = svptrue_b32();
    for (nk_size_t slice_idx = 0; slice_idx < tile_dimension; slice_idx++) {
        svfloat32_t const column0_low_f32x = svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0,
                                                                   (uint32_t)slice_idx);
        svfloat32_t const column0_high_f32x = svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2,
                                                                    (uint32_t)slice_idx);
        svfloat32_t const column1_low_f32x = svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1,
                                                                   (uint32_t)slice_idx);
        svfloat32_t const column1_high_f32x = svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3,
                                                                    (uint32_t)slice_idx);
        svfloat32_t maximum0_low_f32x = column0_low_f32x, maximum0_high_f32x = column0_high_f32x;
        svfloat32_t maximum1_low_f32x = column1_low_f32x, maximum1_high_f32x = column1_high_f32x;
        if (panel_masked) { // hidden keys never raise the maximum
            nk_size_t const position0 = first_position + slice_idx;
            nk_size_t const position1 = position0 + tile_dimension;
            svfloat32_t const hidden_f32x = svdup_f32(NUMKONG_F32_MIN);
            maximum0_low_f32x = svsel_f32(nk_attention_visible_sme_(key_begins_low_u32x, key_ends_low_u32x, position0),
                                          column0_low_f32x, hidden_f32x);
            maximum0_high_f32x = svsel_f32(
                nk_attention_visible_sme_(key_begins_high_u32x, key_ends_high_u32x, position0), column0_high_f32x,
                hidden_f32x);
            maximum1_low_f32x = svsel_f32(nk_attention_visible_sme_(key_begins_low_u32x, key_ends_low_u32x, position1),
                                          column1_low_f32x, hidden_f32x);
            maximum1_high_f32x = svsel_f32(
                nk_attention_visible_sme_(key_begins_high_u32x, key_ends_high_u32x, position1), column1_high_f32x,
                hidden_f32x);
        }
        if (slice_idx < chunk_length) {
            *panel_max_low_f32x = svmax_f32_x(predicate_all_b32x, *panel_max_low_f32x, maximum0_low_f32x);
            *panel_max_high_f32x = svmax_f32_x(predicate_all_b32x, *panel_max_high_f32x, maximum0_high_f32x);
        }
        if (tile_dimension + slice_idx < chunk_length) {
            *panel_max_low_f32x = svmax_f32_x(predicate_all_b32x, *panel_max_low_f32x, maximum1_low_f32x);
            *panel_max_high_f32x = svmax_f32_x(predicate_all_b32x, *panel_max_high_f32x, maximum1_high_f32x);
        }
        nk_f32_t *column0_scores = chunk_scores + slice_idx * block_rows_capacity;
        nk_f32_t *column1_scores = chunk_scores + (tile_dimension + slice_idx) * block_rows_capacity;
        svst1_f32(predicate_all_b32x, (float32_t *)column0_scores, column0_low_f32x);
        svst1_f32(predicate_all_b32x, (float32_t *)(column0_scores + tile_dimension), column0_high_f32x);
        svst1_f32(predicate_all_b32x, (float32_t *)column1_scores, column1_low_f32x);
        svst1_f32(predicate_all_b32x, (float32_t *)(column1_scores + tile_dimension), column1_high_f32x);
    }
}

/** The F32 weights 2^(s · scale₂ − m₂) of position pair @p pair_idx of the score panel at key
 *  @p panel_start, for both row-tiles; positions past @p panel_length and keys hidden when
 *  @p panel_masked take a sentinel that decays to zero weight without NaN. */
NUMKONG_INLINE void nk_attention_pair_weights_sme_streaming_(                                        //
    nk_f32_t const *scores_panel, nk_size_t pair_idx, nk_size_t panel_start, nk_size_t panel_length, //
    int panel_masked, svfloat32_t scale2_f32x, svfloat32_t negated_max2_low_f32x,                    //
    svfloat32_t negated_max2_high_f32x, svuint32_t key_begins_low_u32x,                              //
    svuint32_t key_begins_high_u32x, svuint32_t key_ends_low_u32x, svuint32_t key_ends_high_u32x,    //
    svfloat32_t *weight_even_low_f32x, svfloat32_t *weight_even_high_f32x,                           //
    svfloat32_t *weight_odd_low_f32x, svfloat32_t *weight_odd_high_f32x) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), block_rows_capacity = 2 * tile_dimension;
    svbool_t const predicate_all_b32x = svptrue_b32();
    nk_size_t const position_even = pair_idx * 2, position_odd = position_even + 1;
    nk_f32_t const *even_scores = scores_panel + position_even * block_rows_capacity;
    nk_f32_t const *odd_scores = scores_panel + position_odd * block_rows_capacity;
    svfloat32_t even_low_f32x = svld1_f32(predicate_all_b32x, (float32_t const *)even_scores);
    svfloat32_t even_high_f32x = svld1_f32(predicate_all_b32x, (float32_t const *)(even_scores + tile_dimension));
    svfloat32_t odd_low_f32x = svdup_f32(NUMKONG_F32_MIN);
    svfloat32_t odd_high_f32x = svdup_f32(NUMKONG_F32_MIN);
    if (position_odd < panel_length) {
        odd_low_f32x = svld1_f32(predicate_all_b32x, (float32_t const *)odd_scores);
        odd_high_f32x = svld1_f32(predicate_all_b32x, (float32_t const *)(odd_scores + tile_dimension));
        odd_low_f32x = svmla_f32_x(predicate_all_b32x, negated_max2_low_f32x, odd_low_f32x, scale2_f32x);
        odd_high_f32x = svmla_f32_x(predicate_all_b32x, negated_max2_high_f32x, odd_high_f32x, scale2_f32x);
    }
    even_low_f32x = svmla_f32_x(predicate_all_b32x, negated_max2_low_f32x, even_low_f32x, scale2_f32x);
    even_high_f32x = svmla_f32_x(predicate_all_b32x, negated_max2_high_f32x, even_high_f32x, scale2_f32x);
    if (panel_masked) {
        nk_size_t const position_absolute = panel_start + position_even;
        svfloat32_t const hidden_f32x = svdup_f32(NUMKONG_F32_MIN);
        even_low_f32x = svsel_f32(nk_attention_visible_sme_(key_begins_low_u32x, key_ends_low_u32x, position_absolute),
                                  even_low_f32x, hidden_f32x);
        even_high_f32x = svsel_f32(
            nk_attention_visible_sme_(key_begins_high_u32x, key_ends_high_u32x, position_absolute), even_high_f32x,
            hidden_f32x);
        odd_low_f32x = svsel_f32(
            nk_attention_visible_sme_(key_begins_low_u32x, key_ends_low_u32x, position_absolute + 1), odd_low_f32x,
            hidden_f32x);
        odd_high_f32x = svsel_f32(
            nk_attention_visible_sme_(key_begins_high_u32x, key_ends_high_u32x, position_absolute + 1), odd_high_f32x,
            hidden_f32x);
    }
    svfloat32_t const whole_even_low_f32x = svrintn_f32_x(predicate_all_b32x, even_low_f32x);
    svfloat32_t const whole_even_high_f32x = svrintn_f32_x(predicate_all_b32x, even_high_f32x);
    svfloat32_t const whole_odd_low_f32x = svrintn_f32_x(predicate_all_b32x, odd_low_f32x);
    svfloat32_t const whole_odd_high_f32x = svrintn_f32_x(predicate_all_b32x, odd_high_f32x);
    // Split precision: only the fraction's polynomial runs in F16
    svfloat16_t const fraction_even_f16x = svcvtnt_f16_f32_m(
        svcvt_f16_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, even_low_f32x, whole_even_low_f32x)),
        predicate_all_b32x, svsub_f32_x(predicate_all_b32x, even_high_f32x, whole_even_high_f32x));
    svfloat16_t const fraction_odd_f16x = svcvtnt_f16_f32_m(
        svcvt_f16_f32_x(predicate_all_b32x, svsub_f32_x(predicate_all_b32x, odd_low_f32x, whole_odd_low_f32x)),
        predicate_all_b32x, svsub_f32_x(predicate_all_b32x, odd_high_f32x, whole_odd_high_f32x));
    svfloat16_t const poly_even_f16x = nk_exp2_polynomial_f16x_sme_(fraction_even_f16x);
    svfloat16_t const poly_odd_f16x = nk_exp2_polynomial_f16x_sme_(fraction_odd_f16x);
    *weight_even_low_f32x = svscale_f32_x(predicate_all_b32x, svcvt_f32_f16_x(predicate_all_b32x, poly_even_f16x),
                                          svcvt_s32_f32_x(predicate_all_b32x, whole_even_low_f32x));
    *weight_even_high_f32x = svscale_f32_x(predicate_all_b32x, svcvtlt_f32_f16_x(predicate_all_b32x, poly_even_f16x),
                                           svcvt_s32_f32_x(predicate_all_b32x, whole_even_high_f32x));
    *weight_odd_low_f32x = svscale_f32_x(predicate_all_b32x, svcvt_f32_f16_x(predicate_all_b32x, poly_odd_f16x),
                                         svcvt_s32_f32_x(predicate_all_b32x, whole_odd_low_f32x));
    *weight_odd_high_f32x = svscale_f32_x(predicate_all_b32x, svcvtlt_f32_f16_x(predicate_all_b32x, poly_odd_f16x),
                                          svcvt_s32_f32_x(predicate_all_b32x, whole_odd_high_f32x));
}

/** The multiplier that the weights of the panel's first @p panel_length positions take. From 2²⁴
 *  up, the maximum's product rounds by whole units, which the fused 2^(s · scale₂ − m₂) would
 *  carry into its weight up to an overflow or a zero row sum, so such panels are scaled in place
 *  and take 1. Lanes left at the hidden-key sentinel never need it. */
NUMKONG_INLINE svfloat32_t nk_attention_panel_scale2_sme_streaming_(                //
    nk_f32_t *scores_panel, nk_size_t panel_length, svfloat32_t panel_max_low_f32x, //
    svfloat32_t panel_max_high_f32x, svfloat32_t scale2_f32x) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), block_rows_capacity = 2 * tile_dimension;
    svbool_t const predicate_all_b32x = svptrue_b32();
    svbool_t const visible_low_b32x = svcmpgt_n_f32(predicate_all_b32x, panel_max_low_f32x, NUMKONG_F32_MIN);
    svbool_t const visible_high_b32x = svcmpgt_n_f32(predicate_all_b32x, panel_max_high_f32x, NUMKONG_F32_MIN);
    svbool_t const inexact_low_b32x = svacge_n_f32(
        visible_low_b32x, svmul_f32_x(predicate_all_b32x, panel_max_low_f32x, scale2_f32x), 16777216.0f);
    svbool_t const inexact_high_b32x = svacge_n_f32(
        visible_high_b32x, svmul_f32_x(predicate_all_b32x, panel_max_high_f32x, scale2_f32x), 16777216.0f);
    if (!svptest_any(predicate_all_b32x, svorr_b_z(predicate_all_b32x, inexact_low_b32x, inexact_high_b32x)))
        return scale2_f32x;
    for (nk_size_t element_idx = 0; element_idx < panel_length * block_rows_capacity; element_idx += tile_dimension) {
        svfloat32_t const scores_f32x = svld1_f32(predicate_all_b32x, (float32_t const *)(scores_panel + element_idx));
        svst1_f32(predicate_all_b32x, (float32_t *)(scores_panel + element_idx),
                  svmul_f32_x(predicate_all_b32x, scores_f32x, scale2_f32x));
    }
    return svdup_f32(1.0f);
}

/** Zeroes ZA and accumulates the widening BFMOPA products of the pair-interleaved weights of
 *  @p panel_pairs position pairs against the value channel-tile at @p values_low, and the one at
 *  @p values_high when @p has_second_tile. */
NUMKONG_INLINE void nk_attention_values_bf16_sme_streaming_(nk_u16_t const *weights_panel, nk_u16_t const *values_low,
                                                            nk_u16_t const *values_high, nk_size_t panel_pairs,
                                                            int has_second_tile) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const vector_elements = svcnth();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svzero_za();
    for (nk_size_t pair_idx = 0; pair_idx < panel_pairs; pair_idx++) {
        svbfloat16_t const weights_low_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 0) * vector_elements));
        svbfloat16_t const weights_high_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 1) * vector_elements));
        svbfloat16_t const values_low_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, values_low + pair_idx * vector_elements));
        svmopa_za32_bf16_m(0, predicate_all_b16x, predicate_all_b16x, weights_low_bf16x, values_low_bf16x);
        svmopa_za32_bf16_m(2, predicate_all_b16x, predicate_all_b16x, weights_high_bf16x, values_low_bf16x);
        if (has_second_tile) {
            svbfloat16_t const values_high_bf16x = svreinterpret_bf16_u16(
                svld1_u16(predicate_all_b16x, values_high + pair_idx * vector_elements));
            svmopa_za32_bf16_m(1, predicate_all_b16x, predicate_all_b16x, weights_low_bf16x, values_high_bf16x);
            svmopa_za32_bf16_m(3, predicate_all_b16x, predicate_all_b16x, weights_high_bf16x, values_high_bf16x);
        }
    }
}

/** The F16 twin of @c nk_attention_values_bf16_sme_streaming_. */
NUMKONG_INLINE void nk_attention_values_f16_sme_streaming_(nk_u16_t const *weights_panel, nk_u16_t const *values_low,
                                                           nk_u16_t const *values_high, nk_size_t panel_pairs,
                                                           int has_second_tile) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const vector_elements = svcnth();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svzero_za();
    for (nk_size_t pair_idx = 0; pair_idx < panel_pairs; pair_idx++) {
        svfloat16_t const weights_low_f16x = svreinterpret_f16_u16(
            svld1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 0) * vector_elements));
        svfloat16_t const weights_high_f16x = svreinterpret_f16_u16(
            svld1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 1) * vector_elements));
        svfloat16_t const values_low_f16x = svreinterpret_f16_u16(
            svld1_u16(predicate_all_b16x, values_low + pair_idx * vector_elements));
        svmopa_za32_f16_m(0, predicate_all_b16x, predicate_all_b16x, weights_low_f16x, values_low_f16x);
        svmopa_za32_f16_m(2, predicate_all_b16x, predicate_all_b16x, weights_high_f16x, values_low_f16x);
        if (has_second_tile) {
            svfloat16_t const values_high_f16x = svreinterpret_f16_u16(
                svld1_u16(predicate_all_b16x, values_high + pair_idx * vector_elements));
            svmopa_za32_f16_m(1, predicate_all_b16x, predicate_all_b16x, weights_low_f16x, values_high_f16x);
            svmopa_za32_f16_m(3, predicate_all_b16x, predicate_all_b16x, weights_high_f16x, values_high_f16x);
        }
    }
}

/** Drains the P × V tiles of channel tile @p channel_tile_idx, and of the next one when
 *  @p has_second_tile, into the channel-major accumulator @p o_acc, rescaled by the corrections. */
NUMKONG_INLINE void nk_attention_drain_values_sme_streaming_(nk_f32_t *o_acc, nk_size_t channel_tile_idx,
                                                             int has_second_tile, svfloat32_t correction_low_f32x,
                                                             svfloat32_t correction_high_f32x) NUMKONG_STREAMING_
    __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), block_rows_capacity = 2 * tile_dimension;
    svbool_t const predicate_all_b32x = svptrue_b32();
    for (nk_size_t slice_idx = 0; slice_idx < tile_dimension; slice_idx++) {
        nk_f32_t *accumulator_tile0 = o_acc + (channel_tile_idx * tile_dimension + slice_idx) * block_rows_capacity;
        svfloat32_t o_tile0_low_f32x = svld1_f32(predicate_all_b32x, (float32_t const *)accumulator_tile0);
        svfloat32_t o_tile0_high_f32x = svld1_f32(predicate_all_b32x,
                                                  (float32_t const *)(accumulator_tile0 + tile_dimension));
        o_tile0_low_f32x = svmad_f32_x(
            predicate_all_b32x, o_tile0_low_f32x, correction_low_f32x,
            svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0, (uint32_t)slice_idx));
        o_tile0_high_f32x = svmad_f32_x(
            predicate_all_b32x, o_tile0_high_f32x, correction_high_f32x,
            svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)slice_idx));
        svst1_f32(predicate_all_b32x, (float32_t *)accumulator_tile0, o_tile0_low_f32x);
        svst1_f32(predicate_all_b32x, (float32_t *)(accumulator_tile0 + tile_dimension), o_tile0_high_f32x);
        if (has_second_tile) {
            nk_f32_t *accumulator_tile1 = accumulator_tile0 + tile_dimension * block_rows_capacity;
            svfloat32_t o_tile1_low_f32x = svld1_f32(predicate_all_b32x, (float32_t const *)accumulator_tile1);
            svfloat32_t o_tile1_high_f32x = svld1_f32(predicate_all_b32x,
                                                      (float32_t const *)(accumulator_tile1 + tile_dimension));
            o_tile1_low_f32x = svmad_f32_x(
                predicate_all_b32x, o_tile1_low_f32x, correction_low_f32x,
                svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1, (uint32_t)slice_idx));
            o_tile1_high_f32x = svmad_f32_x(
                predicate_all_b32x, o_tile1_high_f32x, correction_high_f32x,
                svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)slice_idx));
            svst1_f32(predicate_all_b32x, (float32_t *)accumulator_tile1, o_tile1_low_f32x);
            svst1_f32(predicate_all_b32x, (float32_t *)(accumulator_tile1 + tile_dimension), o_tile1_high_f32x);
        }
    }
}

/**
 *  @brief Finishes a block of @p block_rows query rows: scales the channel-major accumulator
 *      lane-wise by @p value_scale over the weight sums and by two to the @p value_exponent, then
 *      transposes it back to output rows through ZA0, one row-tile × channel-tile at a time.
 *
 *  Only the rows from @p store_begin up to @p store_end are stored: to @p output rows,
 *  @p output_stride_floats apart, and when @p log_sum_exp is not null, to it, @p log_sum_exp_stride
 *  apart. Rows that saw no key keep a zero sum and emit zeros.
 */
NUMKONG_INLINE void nk_attention_finish_block_sme_streaming_(                                         //
    nk_f32_t const *o_acc, svfloat32_t running_max2_low_f32x, svfloat32_t running_max2_high_f32x,     //
    svfloat32_t running_sum_low_f32x, svfloat32_t running_sum_high_f32x, nk_size_t depth,             //
    nk_size_t block_rows, nk_size_t store_begin, nk_size_t store_end, nk_f32_t value_scale,           //
    nk_i32_t value_exponent, nk_f32_t *output, nk_size_t output_stride_floats, nk_f32_t *log_sum_exp, //
    nk_size_t log_sum_exp_stride) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), block_rows_capacity = 2 * tile_dimension;
    nk_size_t const channel_tiles = nk_size_divide_round_up_(depth, tile_dimension);
    svbool_t const predicate_all_b32x = svptrue_b32();
    svint32_t const value_exponent_i32x = svdup_s32(value_exponent);
    svfloat32_t const value_scale_f32x = svdup_f32(value_scale);
    // The partition divides first, so a tensor scale near F32's smallest keeps its outputs
    svfloat32_t const inverse_sum_low_f32x = svsel_f32(
        svcmpgt_n_f32(predicate_all_b32x, running_sum_low_f32x, 0.0f),
        svdiv_f32_x(predicate_all_b32x, svdup_f32(1.0f), running_sum_low_f32x), svdup_f32(0.0f));
    svfloat32_t const inverse_sum_high_f32x = svsel_f32(
        svcmpgt_n_f32(predicate_all_b32x, running_sum_high_f32x, 0.0f),
        svdiv_f32_x(predicate_all_b32x, svdup_f32(1.0f), running_sum_high_f32x), svdup_f32(0.0f));
    for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
        nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
        if (tile_row_start >= block_rows) break;
        nk_size_t const rows_valid = (block_rows - tile_row_start < tile_dimension) ? block_rows - tile_row_start
                                                                                    : tile_dimension;
        svfloat32_t const inverse_sum_f32x = row_tile_idx == 0 ? inverse_sum_low_f32x : inverse_sum_high_f32x;
        if (log_sum_exp) {
            nk_f32_t row_maxima2[nk_attention_max_tile_sme_k], row_sums[nk_attention_max_tile_sme_k];
            svst1_f32(predicate_all_b32x, row_maxima2,
                      row_tile_idx == 0 ? running_max2_low_f32x : running_max2_high_f32x);
            svst1_f32(predicate_all_b32x, row_sums, row_tile_idx == 0 ? running_sum_low_f32x : running_sum_high_f32x);
            for (nk_size_t row_in_tile = 0; row_in_tile < rows_valid; row_in_tile++) {
                nk_size_t const row = tile_row_start + row_in_tile;
                if (row < store_begin || row >= store_end) continue;
                log_sum_exp[row * log_sum_exp_stride] = nk_attention_log_sum_exp_serial_(row_maxima2[row_in_tile],
                                                                                         row_sums[row_in_tile]);
            }
        }
        for (nk_size_t channel_tile_idx = 0; channel_tile_idx < channel_tiles; channel_tile_idx++) {
            nk_size_t const channel_start = channel_tile_idx * tile_dimension;
            svbool_t const channel_predicate_b32x = svwhilelt_b32_u64(channel_start, depth);
            svzero_mask_za(nk_sme_zero_za32_tile_0_k);
            for (nk_size_t channel_in_tile = 0; channel_in_tile < tile_dimension; channel_in_tile++) {
                svfloat32_t const accumulated_f32x = svld1_f32(
                    predicate_all_b32x,
                    (float32_t const *)(o_acc + (channel_start + channel_in_tile) * block_rows_capacity +
                                        tile_row_start));
                // Scaling the product rounds once, where the power of two alone may be subnormal
                svfloat32_t const normalized_f32x = svscale_f32_x(
                    predicate_all_b32x,
                    svmul_f32_x(predicate_all_b32x, svmul_f32_x(predicate_all_b32x, accumulated_f32x, inverse_sum_f32x),
                                value_scale_f32x),
                    value_exponent_i32x);
                svwrite_hor_za32_f32_m(0, (uint32_t)channel_in_tile, predicate_all_b32x, normalized_f32x);
            }
            for (nk_size_t row_in_tile = 0; row_in_tile < rows_valid; row_in_tile++) {
                nk_size_t const row = tile_row_start + row_in_tile;
                if (row < store_begin || row >= store_end) continue;
                svst1_ver_za32(0, (uint32_t)row_in_tile, channel_predicate_b32x,
                               output + row * output_stride_floats + channel_start);
            }
        }
    }
}

/**
 *  @brief Attends one block of @p block_rows query rows, staged as pair-interleaved BF16 at
 *      @p queries_low and @p queries_high, over BF16 K and V tile planes.
 *
 *  1. Scores: 2×2 widening BFMOPA blocking (two Q row-tiles × two K position-tiles), one vector
 *     load per MOPA; tiles drain through vertical stores into a position-major F32 panel with one
 *     query per lane.
 *  2. Softmax: lane-parallel running maximum, correction 2^(m_old − m_new), and weight sums;
 *     each position pair's weights convert to pair-interleaved BF16 in registers.
 *  3. P × V: 2×2 widening BFMOPA over position pairs into (row-tile × channel-tile) accumulators;
 *     vertical-slice drains fuse the correction FMA into the channel-major output accumulator,
 *     keeping queries in lanes end to end.
 *
 *  Scores multiply by @p scale2, and @c nk_attention_finish_block_sme_streaming_ stores the rows.
 *  The block's first row sits at key position @p block_first_position under @p band.
 */
NUMKONG_INLINE void nk_attention_block_bf16_sme_streaming_(                                //
    nk_u16_t const *queries_low, nk_u16_t const *queries_high, nk_u16_t const *keys_plane, //
    nk_u16_t const *values_plane, nk_size_t depth, nk_size_t position_count, nk_size_t slot_positions,
    nk_diagonal_band_t band,                                                                         //
    nk_i64_t block_first_position, nk_size_t block_rows, nk_size_t store_begin, nk_size_t store_end, //
    nk_f32_t scale2, nk_f32_t value_scale, nk_i32_t value_exponent, nk_f32_t *output,                //
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp, nk_size_t log_sum_exp_stride) NUMKONG_STREAMING_
    __arm_inout("za") {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const panel_width = nk_attention_panel_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2;
    nk_size_t const channel_tiles = depth_padded / tile_dimension;
    nk_size_t const position_pairs_total = nk_size_round_up_to_multiple_(slot_positions, vector_elements) / 2;

    // Queries stay in lanes, so the accumulator is channel-major: `o_acc[channel][query lane]`
    nk_align_(64) nk_f32_t scores_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u16_t weights_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_f32_t o_acc[nk_attention_max_depth_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u32_t key_begins[2 * nk_attention_max_tile_sme_k]; // visible key range per query lane
    nk_align_(64) nk_u32_t key_ends[2 * nk_attention_max_tile_sme_k];

    svbool_t const predicate_all_b32x = svptrue_b32();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svfloat32_t const scale2_f32x = svdup_f32(scale2);

    // Lanes past the block see no keys; ranges grow monotonically with the row, so the first and
    // last rows bound the block's.
    for (nk_size_t lane_idx = 0; lane_idx < block_rows_capacity; lane_idx++) {
        nk_size_t key_begin = 0, key_end = 0;
        if (lane_idx < block_rows)
            nk_diagonal_band_row_range_(band, block_first_position + (nk_i64_t)lane_idx, position_count, &key_begin,
                                        &key_end);
        key_begins[lane_idx] = (nk_u32_t)key_begin, key_ends[lane_idx] = (nk_u32_t)key_end;
    }
    nk_size_t const block_key_begin = key_begins[0], block_key_end = key_ends[block_rows - 1];
    svuint32_t const key_begins_low_u32x = svld1_u32(predicate_all_b32x, key_begins);
    svuint32_t const key_begins_high_u32x = svld1_u32(predicate_all_b32x, key_begins + tile_dimension);
    svuint32_t const key_ends_low_u32x = svld1_u32(predicate_all_b32x, key_ends);
    svuint32_t const key_ends_high_u32x = svld1_u32(predicate_all_b32x, key_ends + tile_dimension);

    svfloat32_t running_max2_low_f32x = svdup_f32(NUMKONG_F32_MIN); // row-tile 0 queries, one per lane
    svfloat32_t running_max2_high_f32x = svdup_f32(NUMKONG_F32_MIN);
    svfloat32_t running_sum_low_f32x = svdup_f32(0.0f);
    svfloat32_t running_sum_high_f32x = svdup_f32(0.0f);
    for (nk_size_t element_idx = 0; element_idx < depth_padded * block_rows_capacity; element_idx += tile_dimension)
        svst1_f32(predicate_all_b32x, (float32_t *)(o_acc + element_idx), svdup_f32(0.0f));

    // Only panels crossing some row's range boundary pay for per-lane predicates
    for (nk_size_t panel_start = block_key_begin / panel_width * panel_width; panel_start < block_key_end;
         panel_start += panel_width) {
        nk_size_t const panel_length = (block_key_end - panel_start < panel_width) ? block_key_end - panel_start
                                                                                   : panel_width;
        nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_(
            band, block_first_position, block_rows, panel_start, panel_length);
        if (coverage == nk_diagonal_band_outside_k) continue;
        int const panel_masked = coverage == nk_diagonal_band_crossing_k;
        nk_size_t const panel_pairs = nk_size_divide_round_up_(panel_length, 2);

        svfloat32_t panel_max_low_f32x = svdup_f32(NUMKONG_F32_MIN);
        svfloat32_t panel_max_high_f32x = svdup_f32(NUMKONG_F32_MIN);
        for (nk_size_t chunk_start = 0; chunk_start < panel_length; chunk_start += block_rows_capacity) {
            nk_u16_t const *keys_tile0 = keys_plane +
                                         (panel_start + chunk_start) / tile_dimension * depth_pairs * vector_elements;
            nk_attention_scores_bf16_sme_streaming_(queries_low, queries_high, keys_tile0,
                                                    keys_tile0 + depth_pairs * vector_elements, depth_pairs);
            nk_attention_drain_scores_sme_streaming_(
                scores_panel + chunk_start * block_rows_capacity, panel_start + chunk_start, panel_length - chunk_start,
                panel_masked, key_begins_low_u32x, key_begins_high_u32x, key_ends_low_u32x, key_ends_high_u32x,
                &panel_max_low_f32x, &panel_max_high_f32x);
        }

        svfloat32_t const new_max2_low_f32x = svmax_f32_x(
            predicate_all_b32x, running_max2_low_f32x,
            svmul_f32_x(predicate_all_b32x, panel_max_low_f32x, scale2_f32x));
        svfloat32_t const new_max2_high_f32x = svmax_f32_x(
            predicate_all_b32x, running_max2_high_f32x,
            svmul_f32_x(predicate_all_b32x, panel_max_high_f32x, scale2_f32x));
        svfloat32_t const correction_low_f32x = nk_exp2_f32x_sme_(
            svsub_f32_x(predicate_all_b32x, running_max2_low_f32x, new_max2_low_f32x));
        svfloat32_t const correction_high_f32x = nk_exp2_f32x_sme_(
            svsub_f32_x(predicate_all_b32x, running_max2_high_f32x, new_max2_high_f32x));
        running_max2_low_f32x = new_max2_low_f32x;
        running_max2_high_f32x = new_max2_high_f32x;
        svfloat32_t const negated_max2_low_f32x = svneg_f32_x(predicate_all_b32x, new_max2_low_f32x);
        svfloat32_t const negated_max2_high_f32x = svneg_f32_x(predicate_all_b32x, new_max2_high_f32x);
        svfloat32_t const panel_scale2_f32x = nk_attention_panel_scale2_sme_streaming_(
            scores_panel, panel_length, panel_max_low_f32x, panel_max_high_f32x, scale2_f32x);

        svfloat32_t panel_sum_low_f32x = svdup_f32(0.0f);
        svfloat32_t panel_sum_high_f32x = svdup_f32(0.0f);
        for (nk_size_t pair_idx = 0; pair_idx < panel_pairs; pair_idx++) {
            svfloat32_t weight_even_low_f32x, weight_even_high_f32x, weight_odd_low_f32x, weight_odd_high_f32x;
            nk_attention_pair_weights_sme_streaming_(scores_panel, pair_idx, panel_start, panel_length, panel_masked,
                                                     panel_scale2_f32x, negated_max2_low_f32x, negated_max2_high_f32x,
                                                     key_begins_low_u32x, key_begins_high_u32x, key_ends_low_u32x,
                                                     key_ends_high_u32x, &weight_even_low_f32x, &weight_even_high_f32x,
                                                     &weight_odd_low_f32x, &weight_odd_high_f32x);
            panel_sum_low_f32x = svadd_f32_x(
                predicate_all_b32x, panel_sum_low_f32x,
                svadd_f32_x(predicate_all_b32x, weight_even_low_f32x, weight_odd_low_f32x));
            panel_sum_high_f32x = svadd_f32_x(
                predicate_all_b32x, panel_sum_high_f32x,
                svadd_f32_x(predicate_all_b32x, weight_even_high_f32x, weight_odd_high_f32x));
            svst1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 0) * vector_elements,
                      nk_attention_bf16_pair_sme_(weight_even_low_f32x, weight_odd_low_f32x));
            svst1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 1) * vector_elements,
                      nk_attention_bf16_pair_sme_(weight_even_high_f32x, weight_odd_high_f32x));
        }
        running_sum_low_f32x = svmad_f32_x(predicate_all_b32x, running_sum_low_f32x, correction_low_f32x,
                                           panel_sum_low_f32x);
        running_sum_high_f32x = svmad_f32_x(predicate_all_b32x, running_sum_high_f32x, correction_high_f32x,
                                            panel_sum_high_f32x);

        for (nk_size_t channel_tile_idx = 0; channel_tile_idx < channel_tiles; channel_tile_idx += 2) {
            int const has_second_tile = channel_tile_idx + 1 < channel_tiles;
            nk_u16_t const *values_tile0 = values_plane + (channel_tile_idx * position_pairs_total + panel_start / 2) *
                                                              vector_elements;
            nk_attention_values_bf16_sme_streaming_(weights_panel, values_tile0,
                                                    values_tile0 + position_pairs_total * vector_elements, panel_pairs,
                                                    has_second_tile);
            nk_attention_drain_values_sme_streaming_(o_acc, channel_tile_idx, has_second_tile, correction_low_f32x,
                                                     correction_high_f32x);
        }
    }
    nk_attention_finish_block_sme_streaming_(o_acc, running_max2_low_f32x, running_max2_high_f32x, running_sum_low_f32x,
                                             running_sum_high_f32x, depth, block_rows, store_begin, store_end,
                                             value_scale, value_exponent, output, output_stride_floats, log_sum_exp,
                                             log_sum_exp_stride);
}

/** @c nk_attention_block_bf16_sme_streaming_ over F16 queries, tiles and weights. */
NUMKONG_INLINE void nk_attention_block_f16_sme_streaming_(                                 //
    nk_u16_t const *queries_low, nk_u16_t const *queries_high, nk_u16_t const *keys_plane, //
    nk_u16_t const *values_plane, nk_size_t depth, nk_size_t position_count, nk_size_t slot_positions,
    nk_diagonal_band_t band,                                                                         //
    nk_i64_t block_first_position, nk_size_t block_rows, nk_size_t store_begin, nk_size_t store_end, //
    nk_f32_t scale2, nk_f32_t value_scale, nk_i32_t value_exponent, nk_f32_t *output,                //
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp, nk_size_t log_sum_exp_stride) NUMKONG_STREAMING_
    __arm_inout("za") {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const panel_width = nk_attention_panel_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2;
    nk_size_t const channel_tiles = depth_padded / tile_dimension;
    nk_size_t const position_pairs_total = nk_size_round_up_to_multiple_(slot_positions, vector_elements) / 2;

    nk_align_(64) nk_f32_t scores_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u16_t weights_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_f32_t o_acc[nk_attention_max_depth_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u32_t key_begins[2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u32_t key_ends[2 * nk_attention_max_tile_sme_k];

    svbool_t const predicate_all_b32x = svptrue_b32();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svfloat32_t const scale2_f32x = svdup_f32(scale2);

    for (nk_size_t lane_idx = 0; lane_idx < block_rows_capacity; lane_idx++) {
        nk_size_t key_begin = 0, key_end = 0;
        if (lane_idx < block_rows)
            nk_diagonal_band_row_range_(band, block_first_position + (nk_i64_t)lane_idx, position_count, &key_begin,
                                        &key_end);
        key_begins[lane_idx] = (nk_u32_t)key_begin, key_ends[lane_idx] = (nk_u32_t)key_end;
    }
    nk_size_t const block_key_begin = key_begins[0], block_key_end = key_ends[block_rows - 1];
    svuint32_t const key_begins_low_u32x = svld1_u32(predicate_all_b32x, key_begins);
    svuint32_t const key_begins_high_u32x = svld1_u32(predicate_all_b32x, key_begins + tile_dimension);
    svuint32_t const key_ends_low_u32x = svld1_u32(predicate_all_b32x, key_ends);
    svuint32_t const key_ends_high_u32x = svld1_u32(predicate_all_b32x, key_ends + tile_dimension);

    svfloat32_t running_max2_low_f32x = svdup_f32(NUMKONG_F32_MIN);
    svfloat32_t running_max2_high_f32x = svdup_f32(NUMKONG_F32_MIN);
    svfloat32_t running_sum_low_f32x = svdup_f32(0.0f);
    svfloat32_t running_sum_high_f32x = svdup_f32(0.0f);
    for (nk_size_t element_idx = 0; element_idx < depth_padded * block_rows_capacity; element_idx += tile_dimension)
        svst1_f32(predicate_all_b32x, (float32_t *)(o_acc + element_idx), svdup_f32(0.0f));

    for (nk_size_t panel_start = block_key_begin / panel_width * panel_width; panel_start < block_key_end;
         panel_start += panel_width) {
        nk_size_t const panel_length = (block_key_end - panel_start < panel_width) ? block_key_end - panel_start
                                                                                   : panel_width;
        nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_(
            band, block_first_position, block_rows, panel_start, panel_length);
        if (coverage == nk_diagonal_band_outside_k) continue;
        int const panel_masked = coverage == nk_diagonal_band_crossing_k;
        nk_size_t const panel_pairs = nk_size_divide_round_up_(panel_length, 2);

        svfloat32_t panel_max_low_f32x = svdup_f32(NUMKONG_F32_MIN);
        svfloat32_t panel_max_high_f32x = svdup_f32(NUMKONG_F32_MIN);
        for (nk_size_t chunk_start = 0; chunk_start < panel_length; chunk_start += block_rows_capacity) {
            nk_u16_t const *keys_tile0 = keys_plane +
                                         (panel_start + chunk_start) / tile_dimension * depth_pairs * vector_elements;
            nk_attention_scores_f16_sme_streaming_(queries_low, queries_high, keys_tile0,
                                                   keys_tile0 + depth_pairs * vector_elements, depth_pairs);
            nk_attention_drain_scores_sme_streaming_(
                scores_panel + chunk_start * block_rows_capacity, panel_start + chunk_start, panel_length - chunk_start,
                panel_masked, key_begins_low_u32x, key_begins_high_u32x, key_ends_low_u32x, key_ends_high_u32x,
                &panel_max_low_f32x, &panel_max_high_f32x);
        }

        svfloat32_t const new_max2_low_f32x = svmax_f32_x(
            predicate_all_b32x, running_max2_low_f32x,
            svmul_f32_x(predicate_all_b32x, panel_max_low_f32x, scale2_f32x));
        svfloat32_t const new_max2_high_f32x = svmax_f32_x(
            predicate_all_b32x, running_max2_high_f32x,
            svmul_f32_x(predicate_all_b32x, panel_max_high_f32x, scale2_f32x));
        svfloat32_t const correction_low_f32x = nk_exp2_f32x_sme_(
            svsub_f32_x(predicate_all_b32x, running_max2_low_f32x, new_max2_low_f32x));
        svfloat32_t const correction_high_f32x = nk_exp2_f32x_sme_(
            svsub_f32_x(predicate_all_b32x, running_max2_high_f32x, new_max2_high_f32x));
        running_max2_low_f32x = new_max2_low_f32x;
        running_max2_high_f32x = new_max2_high_f32x;
        svfloat32_t const negated_max2_low_f32x = svneg_f32_x(predicate_all_b32x, new_max2_low_f32x);
        svfloat32_t const negated_max2_high_f32x = svneg_f32_x(predicate_all_b32x, new_max2_high_f32x);
        svfloat32_t const panel_scale2_f32x = nk_attention_panel_scale2_sme_streaming_(
            scores_panel, panel_length, panel_max_low_f32x, panel_max_high_f32x, scale2_f32x);

        svfloat32_t panel_sum_low_f32x = svdup_f32(0.0f);
        svfloat32_t panel_sum_high_f32x = svdup_f32(0.0f);
        for (nk_size_t pair_idx = 0; pair_idx < panel_pairs; pair_idx++) {
            svfloat32_t weight_even_low_f32x, weight_even_high_f32x, weight_odd_low_f32x, weight_odd_high_f32x;
            nk_attention_pair_weights_sme_streaming_(scores_panel, pair_idx, panel_start, panel_length, panel_masked,
                                                     panel_scale2_f32x, negated_max2_low_f32x, negated_max2_high_f32x,
                                                     key_begins_low_u32x, key_begins_high_u32x, key_ends_low_u32x,
                                                     key_ends_high_u32x, &weight_even_low_f32x, &weight_even_high_f32x,
                                                     &weight_odd_low_f32x, &weight_odd_high_f32x);
            panel_sum_low_f32x = svadd_f32_x(
                predicate_all_b32x, panel_sum_low_f32x,
                svadd_f32_x(predicate_all_b32x, weight_even_low_f32x, weight_odd_low_f32x));
            panel_sum_high_f32x = svadd_f32_x(
                predicate_all_b32x, panel_sum_high_f32x,
                svadd_f32_x(predicate_all_b32x, weight_even_high_f32x, weight_odd_high_f32x));
            svst1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 0) * vector_elements,
                      nk_attention_f16_pair_sme_(weight_even_low_f32x, weight_odd_low_f32x));
            svst1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 1) * vector_elements,
                      nk_attention_f16_pair_sme_(weight_even_high_f32x, weight_odd_high_f32x));
        }
        running_sum_low_f32x = svmad_f32_x(predicate_all_b32x, running_sum_low_f32x, correction_low_f32x,
                                           panel_sum_low_f32x);
        running_sum_high_f32x = svmad_f32_x(predicate_all_b32x, running_sum_high_f32x, correction_high_f32x,
                                            panel_sum_high_f32x);

        for (nk_size_t channel_tile_idx = 0; channel_tile_idx < channel_tiles; channel_tile_idx += 2) {
            int const has_second_tile = channel_tile_idx + 1 < channel_tiles;
            nk_u16_t const *values_tile0 = values_plane + (channel_tile_idx * position_pairs_total + panel_start / 2) *
                                                              vector_elements;
            nk_attention_values_f16_sme_streaming_(weights_panel, values_tile0,
                                                   values_tile0 + position_pairs_total * vector_elements, panel_pairs,
                                                   has_second_tile);
            nk_attention_drain_values_sme_streaming_(o_acc, channel_tile_idx, has_second_tile, correction_low_f32x,
                                                     correction_high_f32x);
        }
    }
    nk_attention_finish_block_sme_streaming_(o_acc, running_max2_low_f32x, running_max2_high_f32x, running_sum_low_f32x,
                                             running_sum_high_f32x, depth, block_rows, store_begin, store_end,
                                             value_scale, value_exponent, output, output_stride_floats, log_sum_exp,
                                             log_sum_exp_stride);
}

/** The NVFP4 twin of @c nk_attention_scores_f16_sme_streaming_: each key tile's byte codes map
 *  through the E2M1 table and multiply by their positions' block scales in F16, exact products,
 *  eight steps per block. Steps past the depth's blocks hold zero codes and are skipped. */
NUMKONG_INLINE void nk_attention_scores_nvfp4_sme_streaming_(nk_u16_t const *queries_low, nk_u16_t const *queries_high,
                                                             nk_u8_t const *keys_low, nk_u8_t const *keys_high,
                                                             nk_size_t depth_pairs, nk_size_t blocks) NUMKONG_STREAMING_
    __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svuint16x2_t const table_u16x = nk_table16_u16_sme_(nk_nvfp4_table_data_sme_);
    nk_u8_t const *scales_low = keys_low + depth_pairs * vector_elements;
    nk_u8_t const *scales_high = keys_high + depth_pairs * vector_elements;
    svzero_za();
    for (nk_size_t block = 0; block < blocks; block++) {
        svfloat16_t const low_scales_f16x = nk_nvfp4_tile_factors_sme_(scales_low + block * tile_dimension);
        svfloat16_t const high_scales_f16x = nk_nvfp4_tile_factors_sme_(scales_high + block * tile_dimension);
        for (nk_size_t step = block * 8; step != block * 8 + 8; step++) {
            nk_size_t const step_offset = step * vector_elements;
            svfloat16_t const queries_low_f16x = svreinterpret_f16_u16(
                svld1_u16(predicate_all_b16x, queries_low + step_offset));
            svfloat16_t const queries_high_f16x = svreinterpret_f16_u16(
                svld1_u16(predicate_all_b16x, queries_high + step_offset));
            svfloat16_t const keys_low_f16x = nk_nvfp4_b_vector_sme_(table_u16x, keys_low + step_offset,
                                                                     low_scales_f16x);
            svfloat16_t const keys_high_f16x = nk_nvfp4_b_vector_sme_(table_u16x, keys_high + step_offset,
                                                                      high_scales_f16x);
            svmopa_za32_f16_m(0, predicate_all_b16x, predicate_all_b16x, queries_low_f16x, keys_low_f16x);
            svmopa_za32_f16_m(1, predicate_all_b16x, predicate_all_b16x, queries_low_f16x, keys_high_f16x);
            svmopa_za32_f16_m(2, predicate_all_b16x, predicate_all_b16x, queries_high_f16x, keys_low_f16x);
            svmopa_za32_f16_m(3, predicate_all_b16x, predicate_all_b16x, queries_high_f16x, keys_high_f16x);
        }
    }
}

/** The F16 block scales of one value step from its @p value_blocks byte pairs: pair b holds the
 *  even and odd positions' UE4M3 scales of the tile's block b, which spans 16 channels, so 16
 *  words of the vector, each the even position's F16 scale below the odd one's. */
NUMKONG_INLINE svfloat16_t nk_attention_value_scales_nvfp4_sme_(nk_u8_t const *pairs,
                                                                nk_size_t value_blocks) NUMKONG_STREAMING_ {
    nk_u16_t const *table = nk_ue4m3_table_data_sme_;
    svuint32_t scales_u32x = svdup_n_u32(table[pairs[0] & 0x7F] | (nk_u32_t)table[pairs[1] & 0x7F] << 16);
    for (nk_size_t block = 1; block < value_blocks; block++)
        scales_u32x = svsel_u32(
            svwhilelt_b32_u64(0u, block * 16), scales_u32x,
            svdup_n_u32(table[pairs[block * 2] & 0x7F] | (nk_u32_t)table[pairs[block * 2 + 1] & 0x7F] << 16));
    return svreinterpret_f16_u32(scales_u32x);
}

/** The NVFP4 twin of @c nk_attention_values_f16_sme_streaming_ over value channel tiles of
 *  @p position_pairs pairs, from pair @p first_pair: byte codes through the E2M1 table times the
 *  pair's block scales decoded to F16. */
NUMKONG_INLINE void nk_attention_values_nvfp4_sme_streaming_(nk_u16_t const *weights_panel, nk_u8_t const *values_low,
                                                             nk_u8_t const *values_high, nk_size_t position_pairs,
                                                             nk_size_t first_pair, nk_size_t panel_pairs,
                                                             nk_size_t value_blocks,
                                                             int has_second_tile) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const vector_elements = svcnth();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svuint16x2_t const table_u16x = nk_table16_u16_sme_(nk_nvfp4_table_data_sme_);
    nk_u8_t const *scales_low = values_low + position_pairs * vector_elements;
    nk_u8_t const *scales_high = values_high + position_pairs * vector_elements;
    svfloat16_t const zero_f16x = svdup_n_f16(0);
    svzero_za();
    for (nk_size_t pair_idx = 0; pair_idx < panel_pairs; pair_idx++) {
        nk_size_t const pair = first_pair + pair_idx;
        svfloat16_t const weights_low_f16x = svreinterpret_f16_u16(
            svld1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 0) * vector_elements));
        svfloat16_t const weights_high_f16x = svreinterpret_f16_u16(
            svld1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 1) * vector_elements));
        // NaN scales weigh as zeros, as a NaN times a hidden row's zero weight would still reach it
        svfloat16_t const scales_low_f16x = nk_attention_value_scales_nvfp4_sme_(scales_low + pair * value_blocks * 2,
                                                                                 value_blocks);
        svfloat16_t const values_low_f16x = nk_nvfp4_b_vector_sme_(
            table_u16x, values_low + pair * vector_elements,
            svsel_f16(svcmpuo_f16(predicate_all_b16x, scales_low_f16x, scales_low_f16x), zero_f16x, scales_low_f16x));
        svmopa_za32_f16_m(0, predicate_all_b16x, predicate_all_b16x, weights_low_f16x, values_low_f16x);
        svmopa_za32_f16_m(2, predicate_all_b16x, predicate_all_b16x, weights_high_f16x, values_low_f16x);
        if (has_second_tile) {
            svfloat16_t const scales_high_f16x = nk_attention_value_scales_nvfp4_sme_(
                scales_high + pair * value_blocks * 2, value_blocks);
            svfloat16_t const values_high_f16x = nk_nvfp4_b_vector_sme_(
                table_u16x, values_high + pair * vector_elements,
                svsel_f16(svcmpuo_f16(predicate_all_b16x, scales_high_f16x, scales_high_f16x), zero_f16x,
                          scales_high_f16x));
            svmopa_za32_f16_m(1, predicate_all_b16x, predicate_all_b16x, weights_low_f16x, values_high_f16x);
            svmopa_za32_f16_m(3, predicate_all_b16x, predicate_all_b16x, weights_high_f16x, values_high_f16x);
        }
    }
}

/** Sets to NaN the accumulator channels of channel tile @p channel_tile_idx in each V block whose
 *  scale is NaN at a position of the @p panel_pairs pairs from @p first_pair, for the rows whose
 *  keys hold it, as @c nk_attention_values_nvfp4_sme_streaming_ weighs such blocks as zeros. */
NUMKONG_INLINE void nk_attention_value_nans_nvfp4_sme_streaming_(
    nk_f32_t *o_acc, nk_u8_t const *values_tile, nk_size_t channel_tile_idx, nk_size_t position_pairs,
    nk_size_t first_pair, nk_size_t panel_pairs, nk_size_t value_blocks, svuint32_t key_begins_low_u32x,
    svuint32_t key_begins_high_u32x, svuint32_t key_ends_low_u32x, svuint32_t key_ends_high_u32x) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_bytes = svcntb(), block_rows_capacity = 2 * tile_dimension;
    svbool_t const predicate_all_b32x = svptrue_b32();
    svfloat32_t const nan_f32x = svreinterpret_f32_u32(svdup_n_u32(0x7FC00000u));
    nk_u8_t const *scales = values_tile + position_pairs * svcnth() + first_pair * value_blocks * 2;
    nk_size_t const scale_bytes = panel_pairs * value_blocks * 2;
    for (nk_size_t first = 0; first < scale_bytes; first += vector_bytes) {
        svbool_t const predicate_b8x = svwhilelt_b8_u64(first, scale_bytes);
        svuint8_t const codes_u8x = svand_n_u8_x(predicate_b8x, svld1_u8(predicate_b8x, scales + first), 0x7F);
        if (!svptest_any(predicate_b8x, svcmpeq_n_u8(predicate_b8x, codes_u8x, 0x7F))) continue;
        for (nk_size_t index = first; index < scale_bytes && index < first + vector_bytes; index++) {
            if ((scales[index] & 0x7F) != 0x7F) continue;
            nk_size_t const block = index / 2 % value_blocks;
            nk_u32_t const position = (nk_u32_t)((first_pair + index / (value_blocks * 2)) * 2 + index % 2);
            svbool_t const low_b32x = svand_b_z(predicate_all_b32x,
                                                svcmple_n_u32(predicate_all_b32x, key_begins_low_u32x, position),
                                                svcmpgt_n_u32(predicate_all_b32x, key_ends_low_u32x, position));
            svbool_t const high_b32x = svand_b_z(predicate_all_b32x,
                                                 svcmple_n_u32(predicate_all_b32x, key_begins_high_u32x, position),
                                                 svcmpgt_n_u32(predicate_all_b32x, key_ends_high_u32x, position));
            for (nk_size_t slice_idx = block * 16; slice_idx < block * 16 + 16 && slice_idx < tile_dimension;
                 slice_idx++) {
                nk_f32_t *accumulator = o_acc + (channel_tile_idx * tile_dimension + slice_idx) * block_rows_capacity;
                svst1_f32(low_b32x, (float32_t *)accumulator, nan_f32x);
                svst1_f32(high_b32x, (float32_t *)(accumulator + tile_dimension), nan_f32x);
            }
        }
    }
}

/** @c nk_attention_block_f16_sme_streaming_ over NVFP4 planes of byte codes and UE4M3 block scales,
 *  laid out by @c nk_attention_write_keys_nvfp4_sme_streaming_ and its value twin. */
NUMKONG_INLINE void nk_attention_block_nvfp4_sme_streaming_(                              //
    nk_u16_t const *queries_low, nk_u16_t const *queries_high, nk_u8_t const *keys_plane, //
    nk_u8_t const *values_plane, nk_size_t depth, nk_size_t position_count, nk_size_t slot_positions,
    nk_diagonal_band_t band,                                                                         //
    nk_i64_t block_first_position, nk_size_t block_rows, nk_size_t store_begin, nk_size_t store_end, //
    nk_f32_t scale2, nk_f32_t value_scale, nk_i32_t value_exponent, nk_f32_t *output,                //
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp, nk_size_t log_sum_exp_stride) NUMKONG_STREAMING_
    __arm_inout("za") {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const panel_width = nk_attention_panel_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2;
    nk_size_t const channel_tiles = depth_padded / tile_dimension;
    nk_size_t const position_pairs_total = nk_size_round_up_to_multiple_(slot_positions, vector_elements) / 2;
    nk_size_t const blocks = depth / 16, value_blocks = nk_size_divide_round_up_(tile_dimension, 16);
    nk_size_t const key_tile_bytes = tile_dimension * nk_attention_unit_bytes_nvfp4_sme_(depth, tile_dimension);
    nk_size_t const value_tile_bytes = position_pairs_total * (vector_elements + 2 * value_blocks);

    nk_align_(64) nk_f32_t scores_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u16_t weights_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_f32_t o_acc[nk_attention_max_depth_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u32_t key_begins[2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u32_t key_ends[2 * nk_attention_max_tile_sme_k];

    svbool_t const predicate_all_b32x = svptrue_b32();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svfloat32_t const scale2_f32x = svdup_f32(scale2);

    for (nk_size_t lane_idx = 0; lane_idx < block_rows_capacity; lane_idx++) {
        nk_size_t key_begin = 0, key_end = 0;
        if (lane_idx < block_rows)
            nk_diagonal_band_row_range_(band, block_first_position + (nk_i64_t)lane_idx, position_count, &key_begin,
                                        &key_end);
        key_begins[lane_idx] = (nk_u32_t)key_begin, key_ends[lane_idx] = (nk_u32_t)key_end;
    }
    nk_size_t const block_key_begin = key_begins[0], block_key_end = key_ends[block_rows - 1];
    svuint32_t const key_begins_low_u32x = svld1_u32(predicate_all_b32x, key_begins);
    svuint32_t const key_begins_high_u32x = svld1_u32(predicate_all_b32x, key_begins + tile_dimension);
    svuint32_t const key_ends_low_u32x = svld1_u32(predicate_all_b32x, key_ends);
    svuint32_t const key_ends_high_u32x = svld1_u32(predicate_all_b32x, key_ends + tile_dimension);

    svfloat32_t running_max2_low_f32x = svdup_f32(NUMKONG_F32_MIN);
    svfloat32_t running_max2_high_f32x = svdup_f32(NUMKONG_F32_MIN);
    svfloat32_t running_sum_low_f32x = svdup_f32(0.0f);
    svfloat32_t running_sum_high_f32x = svdup_f32(0.0f);
    for (nk_size_t element_idx = 0; element_idx < depth_padded * block_rows_capacity; element_idx += tile_dimension)
        svst1_f32(predicate_all_b32x, (float32_t *)(o_acc + element_idx), svdup_f32(0.0f));

    for (nk_size_t panel_start = block_key_begin / panel_width * panel_width; panel_start < block_key_end;
         panel_start += panel_width) {
        nk_size_t const panel_length = (block_key_end - panel_start < panel_width) ? block_key_end - panel_start
                                                                                   : panel_width;
        nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_(
            band, block_first_position, block_rows, panel_start, panel_length);
        if (coverage == nk_diagonal_band_outside_k) continue;
        int const panel_masked = coverage == nk_diagonal_band_crossing_k;
        nk_size_t const panel_pairs = nk_size_divide_round_up_(panel_length, 2);

        svfloat32_t panel_max_low_f32x = svdup_f32(NUMKONG_F32_MIN);
        svfloat32_t panel_max_high_f32x = svdup_f32(NUMKONG_F32_MIN);
        for (nk_size_t chunk_start = 0; chunk_start < panel_length; chunk_start += block_rows_capacity) {
            nk_u8_t const *keys_tile0 = keys_plane + (panel_start + chunk_start) / tile_dimension * key_tile_bytes;
            nk_attention_scores_nvfp4_sme_streaming_(queries_low, queries_high, keys_tile0, keys_tile0 + key_tile_bytes,
                                                     depth_pairs, blocks);
            nk_attention_drain_scores_sme_streaming_(
                scores_panel + chunk_start * block_rows_capacity, panel_start + chunk_start, panel_length - chunk_start,
                panel_masked, key_begins_low_u32x, key_begins_high_u32x, key_ends_low_u32x, key_ends_high_u32x,
                &panel_max_low_f32x, &panel_max_high_f32x);
        }

        svfloat32_t const new_max2_low_f32x = svmax_f32_x(
            predicate_all_b32x, running_max2_low_f32x,
            svmul_f32_x(predicate_all_b32x, panel_max_low_f32x, scale2_f32x));
        svfloat32_t const new_max2_high_f32x = svmax_f32_x(
            predicate_all_b32x, running_max2_high_f32x,
            svmul_f32_x(predicate_all_b32x, panel_max_high_f32x, scale2_f32x));
        svfloat32_t const correction_low_f32x = nk_exp2_f32x_sme_(
            svsub_f32_x(predicate_all_b32x, running_max2_low_f32x, new_max2_low_f32x));
        svfloat32_t const correction_high_f32x = nk_exp2_f32x_sme_(
            svsub_f32_x(predicate_all_b32x, running_max2_high_f32x, new_max2_high_f32x));
        running_max2_low_f32x = new_max2_low_f32x;
        running_max2_high_f32x = new_max2_high_f32x;
        svfloat32_t const negated_max2_low_f32x = svneg_f32_x(predicate_all_b32x, new_max2_low_f32x);
        svfloat32_t const negated_max2_high_f32x = svneg_f32_x(predicate_all_b32x, new_max2_high_f32x);
        svfloat32_t const panel_scale2_f32x = nk_attention_panel_scale2_sme_streaming_(
            scores_panel, panel_length, panel_max_low_f32x, panel_max_high_f32x, scale2_f32x);

        svfloat32_t panel_sum_low_f32x = svdup_f32(0.0f);
        svfloat32_t panel_sum_high_f32x = svdup_f32(0.0f);
        for (nk_size_t pair_idx = 0; pair_idx < panel_pairs; pair_idx++) {
            svfloat32_t weight_even_low_f32x, weight_even_high_f32x, weight_odd_low_f32x, weight_odd_high_f32x;
            nk_attention_pair_weights_sme_streaming_(scores_panel, pair_idx, panel_start, panel_length, panel_masked,
                                                     panel_scale2_f32x, negated_max2_low_f32x, negated_max2_high_f32x,
                                                     key_begins_low_u32x, key_begins_high_u32x, key_ends_low_u32x,
                                                     key_ends_high_u32x, &weight_even_low_f32x, &weight_even_high_f32x,
                                                     &weight_odd_low_f32x, &weight_odd_high_f32x);
            panel_sum_low_f32x = svadd_f32_x(
                predicate_all_b32x, panel_sum_low_f32x,
                svadd_f32_x(predicate_all_b32x, weight_even_low_f32x, weight_odd_low_f32x));
            panel_sum_high_f32x = svadd_f32_x(
                predicate_all_b32x, panel_sum_high_f32x,
                svadd_f32_x(predicate_all_b32x, weight_even_high_f32x, weight_odd_high_f32x));
            svst1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 0) * vector_elements,
                      nk_attention_f16_pair_sme_(weight_even_low_f32x, weight_odd_low_f32x));
            svst1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 1) * vector_elements,
                      nk_attention_f16_pair_sme_(weight_even_high_f32x, weight_odd_high_f32x));
        }
        running_sum_low_f32x = svmad_f32_x(predicate_all_b32x, running_sum_low_f32x, correction_low_f32x,
                                           panel_sum_low_f32x);
        running_sum_high_f32x = svmad_f32_x(predicate_all_b32x, running_sum_high_f32x, correction_high_f32x,
                                            panel_sum_high_f32x);

        for (nk_size_t channel_tile_idx = 0; channel_tile_idx < channel_tiles; channel_tile_idx += 2) {
            int const has_second_tile = channel_tile_idx + 1 < channel_tiles;
            nk_u8_t const *values_tile0 = values_plane + channel_tile_idx * value_tile_bytes;
            nk_attention_values_nvfp4_sme_streaming_(weights_panel, values_tile0, values_tile0 + value_tile_bytes,
                                                     position_pairs_total, panel_start / 2, panel_pairs, value_blocks,
                                                     has_second_tile);
            nk_attention_drain_values_sme_streaming_(o_acc, channel_tile_idx, has_second_tile, correction_low_f32x,
                                                     correction_high_f32x);
        }
        for (nk_size_t channel_tile_idx = 0; channel_tile_idx < channel_tiles; channel_tile_idx++)
            nk_attention_value_nans_nvfp4_sme_streaming_(o_acc, values_plane + channel_tile_idx * value_tile_bytes,
                                                         channel_tile_idx, position_pairs_total, panel_start / 2,
                                                         panel_pairs, value_blocks, key_begins_low_u32x,
                                                         key_begins_high_u32x, key_ends_low_u32x, key_ends_high_u32x);
    }
    nk_attention_finish_block_sme_streaming_(o_acc, running_max2_low_f32x, running_max2_high_f32x, running_sum_low_f32x,
                                             running_sum_high_f32x, depth, block_rows, store_begin, store_end,
                                             value_scale, value_exponent, output, output_stride_floats, log_sum_exp,
                                             log_sum_exp_stride);
}

/** Bytes per position of an MXFP4 plane of byte codes: one per code, the depth padded to whole
 *  channel tiles, and one UE8M0 scale code per block of 32. */
NUMKONG_INLINE nk_size_t nk_attention_unit_bytes_mxfp4_sme_(nk_size_t depth,
                                                            nk_size_t tile_dimension) NUMKONG_STREAMABLE_ {
    return nk_size_round_up_to_multiple_(depth, tile_dimension) + depth / 32;
}

/** Writes the MXFP4 key rows of positions @p position_begin up to @p position_end, whose codes and
 *  scales sit @p codes_stride and @p scales_stride bytes apart, into their tile of a plane: byte
 *  codes pair-interleaved through the ZA0.H transpose, as @c nk_pack_fp4_codes_sme_ lays them, then
 *  per block one raw UE8M0 scale code per position. Other positions keep their bytes. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_write_keys_mxfp4_sme_streaming_(
    nk_u8_t const *codes, nk_size_t codes_stride, nk_u8_t const *scales, nk_size_t scales_stride,
    nk_size_t position_begin, nk_size_t position_end, nk_size_t depth, nk_u8_t *keys_plane) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), vector_bytes = svcntb();
    nk_size_t const depth_pairs = nk_size_round_up_to_multiple_(depth, tile_dimension) / 2, blocks = depth / 32;
    nk_size_t const tile_bytes = tile_dimension * nk_attention_unit_bytes_mxfp4_sme_(depth, tile_dimension);
    nk_size_t const position_start = position_begin - position_begin % tile_dimension;
    nk_size_t const lane_begin = position_begin - position_start, lane_end = position_end - position_start;
    svbool_t const predicate_all_b8x = svptrue_b8(), predicate_all_b16x = svptrue_b16();
    svbool_t const fresh_b16x = svbic_b_z(predicate_all_b16x, svwhilelt_b16_u64(0u, lane_end),
                                          svwhilelt_b16_u64(0u, lane_begin));
    nk_u8_t *tile_codes = keys_plane + position_start / tile_dimension * tile_bytes;
    nk_u8_t *tile_scales = tile_codes + depth_pairs * vector_elements;
    for (nk_size_t dims = 0; dims < depth; dims += vector_bytes) {
        nk_size_t const count = depth - dims < vector_bytes ? depth - dims : vector_bytes;
        svzero_mask_za(nk_sme_zero_za16_tile_0_k);
        for (nk_size_t lane = lane_begin; lane < lane_end; lane++) {
            svuint8_t const pairs_u8x = svld1_u8(svwhilelt_b8_u64(0u, count / 2),
                                                 codes + (lane - lane_begin) * codes_stride + dims / 2);
            svuint8_t const codes_u8x = svzip1_u8(svand_n_u8_x(predicate_all_b8x, pairs_u8x, 0x0F),
                                                  svlsr_n_u8_x(predicate_all_b8x, pairs_u8x, 4));
            svwrite_hor_za16_u16_m(0, (uint32_t)lane, predicate_all_b16x, svreinterpret_u16_u8(codes_u8x));
        }
        for (nk_size_t step = 0; step < count / 2; step++)
            svst1_ver_za16(0, (uint32_t)step, fresh_b16x, tile_codes + (dims / 2 + step) * vector_elements);
    }
    nk_attention_write_key_scales_sme_(scales, scales_stride, lane_begin, lane_end, blocks, tile_scales);
}

/** Writes the MXFP4 value rows of positions @p position_begin up to @p position_end into a plane of
 *  @p positions_padded positions: per channel tile, each position pair's byte codes through one
 *  @c ZIP1, then after every channel tile, per position pair and block, the even position's raw
 *  UE8M0 scale code and the odd one's. */
NUMKONG_OUTLINED void nk_attention_write_values_mxfp4_sme_streaming_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                                     nk_u8_t const *scales, nk_size_t scales_stride,
                                                                     nk_size_t position_begin, nk_size_t position_end,
                                                                     nk_size_t depth, nk_size_t positions_padded,
                                                                     nk_u8_t *values_plane) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), vector_bytes = svcntb(), blocks = depth / 32;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const pairs = positions_padded / 2, tile_bytes = pairs * vector_elements;
    svbool_t const predicate_all_b8x = svptrue_b8(), elements_b8x = svwhilelt_b8_u64(0u, vector_elements);
    svuint8_t const parities_u8x = svand_n_u8_x(predicate_all_b8x, svindex_u8(0, 1), 1);
    nk_u8_t *pair_scales = values_plane + depth_padded / tile_dimension * tile_bytes;
    for (nk_size_t position_even = position_begin - position_begin % 2; position_even < position_end;
         position_even += 2) {
        nk_size_t const lanes_begin = nk_max_of_two(position_even, position_begin) - position_even;
        nk_size_t const lanes_end = nk_min_of_two(position_even + 2, position_end) - position_even;
        // A partner outside the range reloads one inside it; the mask keeps it out of the store
        nk_size_t const even_row = position_even + lanes_begin - position_begin,
                        odd_row = position_even + lanes_end - 1 - position_begin;
        svbool_t const fresh_b8x = svand_b_z(predicate_all_b8x,
                                             svcmpge_n_u8(predicate_all_b8x, parities_u8x, (nk_u8_t)lanes_begin),
                                             svcmplt_n_u8(predicate_all_b8x, parities_u8x, (nk_u8_t)lanes_end));
        svbool_t const codes_b8x = svand_b_z(predicate_all_b8x, elements_b8x, fresh_b8x);
        for (nk_size_t channel_start = 0; channel_start < depth_padded; channel_start += tile_dimension) {
            nk_size_t const channels = depth - channel_start < tile_dimension ? depth - channel_start : tile_dimension;
            svbool_t const pairs_b8x = svwhilelt_b8_u64(0u, channels / 2);
            nk_u8_t *tile_codes = values_plane + channel_start / tile_dimension * tile_bytes;
            svuint8_t const even_pairs_u8x = svld1_u8(pairs_b8x, codes + even_row * codes_stride + channel_start / 2);
            svuint8_t const odd_pairs_u8x = svld1_u8(pairs_b8x, codes + odd_row * codes_stride + channel_start / 2);
            svuint8_t const even_u8x = svzip1_u8(svand_n_u8_x(predicate_all_b8x, even_pairs_u8x, 0x0F),
                                                 svlsr_n_u8_x(predicate_all_b8x, even_pairs_u8x, 4));
            svuint8_t const odd_u8x = svzip1_u8(svand_n_u8_x(predicate_all_b8x, odd_pairs_u8x, 0x0F),
                                                svlsr_n_u8_x(predicate_all_b8x, odd_pairs_u8x, 4));
            svst1_u8(codes_b8x, tile_codes + position_even / 2 * vector_elements, svzip1_u8(even_u8x, odd_u8x));
        }
        for (nk_size_t block_first = 0; block_first < blocks; block_first += vector_bytes / 2) {
            svbool_t const blocks_b8x = svwhilelt_b8_u64(block_first, blocks);
            svuint8_t const even_scales_u8x = svld1_u8(blocks_b8x, scales + even_row * scales_stride + block_first);
            svuint8_t const odd_scales_u8x = svld1_u8(blocks_b8x, scales + odd_row * scales_stride + block_first);
            svst1_u8(svand_b_z(predicate_all_b8x, svwhilelt_b8_u64(2 * block_first, 2 * blocks), fresh_b8x),
                     pair_scales + (position_even / 2 * blocks + block_first) * 2,
                     svzip1_u8(even_scales_u8x, odd_scales_u8x));
        }
    }
}

/** The MXFP4 twin of @c nk_attention_scores_bf16_sme_streaming_: each key tile's byte codes map
 *  through the E2M1 table to BF16, less their positions' block decrements against @p top, sixteen
 *  steps per block. Steps past the depth's blocks hold zero codes and are skipped. */
NUMKONG_INLINE void nk_attention_scores_mxfp4_sme_streaming_(nk_u16_t const *queries_low, nk_u16_t const *queries_high,
                                                             nk_u8_t const *keys_low, nk_u8_t const *keys_high,
                                                             nk_size_t depth_pairs, nk_size_t blocks,
                                                             nk_u16_t top) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svuint16x2_t const table_u16x = nk_table16_u16_sme_(nk_mxfp4_table_data_sme_);
    nk_u8_t const *scales_low = keys_low + depth_pairs * vector_elements;
    nk_u8_t const *scales_high = keys_high + depth_pairs * vector_elements;
    svzero_za();
    for (nk_size_t block = 0; block < blocks; block++) {
        svuint16_t const low_decrements_u16x = nk_mxfp4_tile_decrements_sme_(scales_low + block * tile_dimension, top);
        svuint16_t const high_decrements_u16x = nk_mxfp4_tile_decrements_sme_(scales_high + block * tile_dimension,
                                                                              top);
        for (nk_size_t step = block * 16; step != block * 16 + 16; step++) {
            nk_size_t const step_offset = step * vector_elements;
            svbfloat16_t const queries_low_bf16x = svreinterpret_bf16_u16(
                svld1_u16(predicate_all_b16x, queries_low + step_offset));
            svbfloat16_t const queries_high_bf16x = svreinterpret_bf16_u16(
                svld1_u16(predicate_all_b16x, queries_high + step_offset));
            svbfloat16_t const keys_low_bf16x = nk_mxfp4_b_vector_sme_(table_u16x, keys_low + step_offset,
                                                                       low_decrements_u16x);
            svbfloat16_t const keys_high_bf16x = nk_mxfp4_b_vector_sme_(table_u16x, keys_high + step_offset,
                                                                        high_decrements_u16x);
            svmopa_za32_bf16_m(0, predicate_all_b16x, predicate_all_b16x, queries_low_bf16x, keys_low_bf16x);
            svmopa_za32_bf16_m(1, predicate_all_b16x, predicate_all_b16x, queries_low_bf16x, keys_high_bf16x);
            svmopa_za32_bf16_m(2, predicate_all_b16x, predicate_all_b16x, queries_high_bf16x, keys_low_bf16x);
            svmopa_za32_bf16_m(3, predicate_all_b16x, predicate_all_b16x, queries_high_bf16x, keys_high_bf16x);
        }
    }
}

/** Decodes @p count UE8M0 scale codes at @p scales into BF16 decrements at @p decrements: @p top
 *  less each code in binades, all ones for a zero scale, as @c nk_mxfp4_tile_decrements_sme_. */
NUMKONG_INLINE void nk_attention_value_decrements_mxfp4_sme_(nk_u8_t const *scales, nk_size_t count, nk_u16_t top,
                                                             nk_u16_t *decrements) NUMKONG_STREAMING_ {
    nk_size_t const vector_elements = svcnth();
    svbool_t const predicate_all_b16x = svptrue_b16();
    for (nk_size_t first = 0; first < count; first += vector_elements) {
        svbool_t const scales_b16x = svwhilelt_b16_u64(first, count);
        svuint16_t const codes_u16x = svld1ub_u16(scales_b16x, scales + first);
        svst1_u16(scales_b16x, decrements + first,
                  svsel_u16(svcmpeq_n_u16(predicate_all_b16x, codes_u16x, 0), svdup_n_u16(0xFFFF),
                            svlsl_n_u16_x(predicate_all_b16x, svsubr_n_u16_x(predicate_all_b16x, codes_u16x, top), 7)));
    }
}

/** The MXFP4 twin of @c nk_attention_values_bf16_sme_streaming_ over value channel tiles of byte
 *  codes from pair @p first_pair: codes through the E2M1 table to BF16, less the pair's block
 *  decrements from @p value_scales against @p top. */
NUMKONG_INLINE void nk_attention_values_mxfp4_sme_streaming_(nk_u16_t const *weights_panel, nk_u8_t const *values_low,
                                                             nk_u8_t const *values_high, nk_u8_t const *value_scales,
                                                             nk_size_t blocks, nk_size_t channel_first,
                                                             nk_size_t first_pair, nk_size_t panel_pairs, nk_u16_t top,
                                                             int has_second_tile) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth();
    nk_size_t const low_first = channel_first / 32, high_first = (channel_first + tile_dimension) / 32;
    svbool_t const predicate_all_b16x = svptrue_b16(), predicate_all_b32x = svptrue_b32();
    svbool_t const low_blocks_b32x = svwhilelt_b32_u64(low_first, blocks),
                   high_blocks_b32x = svwhilelt_b32_u64(high_first, blocks);
    svuint16x2_t const table_u16x = nk_table16_u16_sme_(nk_mxfp4_table_data_sme_);
    svuint32_t const low_lanes_u32x = svlsr_n_u32_x(predicate_all_b32x, svindex_u32(channel_first % 32, 1), 5);
    svuint32_t const high_lanes_u32x = svlsr_n_u32_x(predicate_all_b32x,
                                                     svindex_u32((channel_first + tile_dimension) % 32, 1), 5);
    nk_align_(64) nk_u16_t decrements[nk_attention_panel_sme_k * (nk_attention_max_depth_sme_k / 32)];
    nk_attention_value_decrements_mxfp4_sme_(value_scales + first_pair * blocks * 2, panel_pairs * blocks * 2, top,
                                             decrements);
    svzero_za();
    for (nk_size_t pair_idx = 0; pair_idx < panel_pairs; pair_idx++) {
        nk_size_t const pair = first_pair + pair_idx;
        nk_u32_t const *pair_decrements = (nk_u32_t const *)decrements + pair_idx * blocks;
        svbfloat16_t const weights_low_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 0) * vector_elements));
        svbfloat16_t const weights_high_bf16x = svreinterpret_bf16_u16(
            svld1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 1) * vector_elements));
        svbfloat16_t const values_low_bf16x = nk_mxfp4_b_vector_sme_(
            table_u16x, values_low + pair * vector_elements,
            svreinterpret_u16_u32(svtbl_u32(svld1_u32(low_blocks_b32x, pair_decrements + low_first), low_lanes_u32x)));
        svmopa_za32_bf16_m(0, predicate_all_b16x, predicate_all_b16x, weights_low_bf16x, values_low_bf16x);
        svmopa_za32_bf16_m(2, predicate_all_b16x, predicate_all_b16x, weights_high_bf16x, values_low_bf16x);
        if (has_second_tile) {
            svbfloat16_t const values_high_bf16x = nk_mxfp4_b_vector_sme_(
                table_u16x, values_high + pair * vector_elements,
                svreinterpret_u16_u32(
                    svtbl_u32(svld1_u32(high_blocks_b32x, pair_decrements + high_first), high_lanes_u32x)));
            svmopa_za32_bf16_m(1, predicate_all_b16x, predicate_all_b16x, weights_low_bf16x, values_high_bf16x);
            svmopa_za32_bf16_m(3, predicate_all_b16x, predicate_all_b16x, weights_high_bf16x, values_high_bf16x);
        }
    }
}

/** @c nk_attention_block_bf16_sme_streaming_ over MXFP4 planes of byte codes and raw UE8M0 block
 *  scales, laid out by @c nk_attention_write_keys_mxfp4_sme_streaming_ and its value twin: keys and
 *  values decode against their planes' largest scale codes @p key_top and @p value_top, so the
 *  score multiplier and @p value_exponent carry the planes' exponent entries. */
NUMKONG_INLINE void nk_attention_block_mxfp4_sme_streaming_(                              //
    nk_u16_t const *queries_low, nk_u16_t const *queries_high, nk_u8_t const *keys_plane, //
    nk_u8_t const *values_plane, nk_size_t depth, nk_size_t position_count, nk_size_t slot_positions,
    nk_diagonal_band_t band,                                                                         //
    nk_i64_t block_first_position, nk_size_t block_rows, nk_size_t store_begin, nk_size_t store_end, //
    nk_f32_t scale2, nk_u16_t key_top, nk_u16_t value_top, nk_i32_t value_exponent, nk_f32_t *output,
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp, nk_size_t log_sum_exp_stride) NUMKONG_STREAMING_
    __arm_inout("za") {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const panel_width = nk_attention_panel_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2;
    nk_size_t const channel_tiles = depth_padded / tile_dimension;
    nk_size_t const position_pairs_total = nk_size_round_up_to_multiple_(slot_positions, vector_elements) / 2;
    nk_size_t const blocks = depth / 32;
    nk_size_t const key_tile_bytes = tile_dimension * nk_attention_unit_bytes_mxfp4_sme_(depth, tile_dimension);
    nk_size_t const value_tile_bytes = position_pairs_total * vector_elements;
    nk_u8_t const *value_scales = values_plane + channel_tiles * value_tile_bytes;

    nk_align_(64) nk_f32_t scores_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u16_t weights_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_f32_t o_acc[nk_attention_max_depth_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u32_t key_begins[2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u32_t key_ends[2 * nk_attention_max_tile_sme_k];

    svbool_t const predicate_all_b32x = svptrue_b32();
    svbool_t const predicate_all_b16x = svptrue_b16();
    svfloat32_t const scale2_f32x = svdup_f32(scale2);

    for (nk_size_t lane_idx = 0; lane_idx < block_rows_capacity; lane_idx++) {
        nk_size_t key_begin = 0, key_end = 0;
        if (lane_idx < block_rows)
            nk_diagonal_band_row_range_(band, block_first_position + (nk_i64_t)lane_idx, position_count, &key_begin,
                                        &key_end);
        key_begins[lane_idx] = (nk_u32_t)key_begin, key_ends[lane_idx] = (nk_u32_t)key_end;
    }
    nk_size_t const block_key_begin = key_begins[0], block_key_end = key_ends[block_rows - 1];
    svuint32_t const key_begins_low_u32x = svld1_u32(predicate_all_b32x, key_begins);
    svuint32_t const key_begins_high_u32x = svld1_u32(predicate_all_b32x, key_begins + tile_dimension);
    svuint32_t const key_ends_low_u32x = svld1_u32(predicate_all_b32x, key_ends);
    svuint32_t const key_ends_high_u32x = svld1_u32(predicate_all_b32x, key_ends + tile_dimension);

    svfloat32_t running_max2_low_f32x = svdup_f32(NUMKONG_F32_MIN);
    svfloat32_t running_max2_high_f32x = svdup_f32(NUMKONG_F32_MIN);
    svfloat32_t running_sum_low_f32x = svdup_f32(0.0f);
    svfloat32_t running_sum_high_f32x = svdup_f32(0.0f);
    for (nk_size_t element_idx = 0; element_idx < depth_padded * block_rows_capacity; element_idx += tile_dimension)
        svst1_f32(predicate_all_b32x, (float32_t *)(o_acc + element_idx), svdup_f32(0.0f));

    for (nk_size_t panel_start = block_key_begin / panel_width * panel_width; panel_start < block_key_end;
         panel_start += panel_width) {
        nk_size_t const panel_length = (block_key_end - panel_start < panel_width) ? block_key_end - panel_start
                                                                                   : panel_width;
        nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_(
            band, block_first_position, block_rows, panel_start, panel_length);
        if (coverage == nk_diagonal_band_outside_k) continue;
        int const panel_masked = coverage == nk_diagonal_band_crossing_k;
        nk_size_t const panel_pairs = nk_size_divide_round_up_(panel_length, 2);

        svfloat32_t panel_max_low_f32x = svdup_f32(NUMKONG_F32_MIN);
        svfloat32_t panel_max_high_f32x = svdup_f32(NUMKONG_F32_MIN);
        for (nk_size_t chunk_start = 0; chunk_start < panel_length; chunk_start += block_rows_capacity) {
            nk_u8_t const *keys_tile0 = keys_plane + (panel_start + chunk_start) / tile_dimension * key_tile_bytes;
            nk_attention_scores_mxfp4_sme_streaming_(queries_low, queries_high, keys_tile0, keys_tile0 + key_tile_bytes,
                                                     depth_pairs, blocks, key_top);
            nk_attention_drain_scores_sme_streaming_(
                scores_panel + chunk_start * block_rows_capacity, panel_start + chunk_start, panel_length - chunk_start,
                panel_masked, key_begins_low_u32x, key_begins_high_u32x, key_ends_low_u32x, key_ends_high_u32x,
                &panel_max_low_f32x, &panel_max_high_f32x);
        }

        svfloat32_t const new_max2_low_f32x = svmax_f32_x(
            predicate_all_b32x, running_max2_low_f32x,
            svmul_f32_x(predicate_all_b32x, panel_max_low_f32x, scale2_f32x));
        svfloat32_t const new_max2_high_f32x = svmax_f32_x(
            predicate_all_b32x, running_max2_high_f32x,
            svmul_f32_x(predicate_all_b32x, panel_max_high_f32x, scale2_f32x));
        svfloat32_t const correction_low_f32x = nk_exp2_f32x_sme_(
            svsub_f32_x(predicate_all_b32x, running_max2_low_f32x, new_max2_low_f32x));
        svfloat32_t const correction_high_f32x = nk_exp2_f32x_sme_(
            svsub_f32_x(predicate_all_b32x, running_max2_high_f32x, new_max2_high_f32x));
        running_max2_low_f32x = new_max2_low_f32x;
        running_max2_high_f32x = new_max2_high_f32x;
        svfloat32_t const negated_max2_low_f32x = svneg_f32_x(predicate_all_b32x, new_max2_low_f32x);
        svfloat32_t const negated_max2_high_f32x = svneg_f32_x(predicate_all_b32x, new_max2_high_f32x);
        svfloat32_t const panel_scale2_f32x = nk_attention_panel_scale2_sme_streaming_(
            scores_panel, panel_length, panel_max_low_f32x, panel_max_high_f32x, scale2_f32x);

        svfloat32_t panel_sum_low_f32x = svdup_f32(0.0f);
        svfloat32_t panel_sum_high_f32x = svdup_f32(0.0f);
        for (nk_size_t pair_idx = 0; pair_idx < panel_pairs; pair_idx++) {
            svfloat32_t weight_even_low_f32x, weight_even_high_f32x, weight_odd_low_f32x, weight_odd_high_f32x;
            nk_attention_pair_weights_sme_streaming_(scores_panel, pair_idx, panel_start, panel_length, panel_masked,
                                                     panel_scale2_f32x, negated_max2_low_f32x, negated_max2_high_f32x,
                                                     key_begins_low_u32x, key_begins_high_u32x, key_ends_low_u32x,
                                                     key_ends_high_u32x, &weight_even_low_f32x, &weight_even_high_f32x,
                                                     &weight_odd_low_f32x, &weight_odd_high_f32x);
            panel_sum_low_f32x = svadd_f32_x(
                predicate_all_b32x, panel_sum_low_f32x,
                svadd_f32_x(predicate_all_b32x, weight_even_low_f32x, weight_odd_low_f32x));
            panel_sum_high_f32x = svadd_f32_x(
                predicate_all_b32x, panel_sum_high_f32x,
                svadd_f32_x(predicate_all_b32x, weight_even_high_f32x, weight_odd_high_f32x));
            svst1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 0) * vector_elements,
                      nk_attention_bf16_pair_sme_(weight_even_low_f32x, weight_odd_low_f32x));
            svst1_u16(predicate_all_b16x, weights_panel + (pair_idx * 2 + 1) * vector_elements,
                      nk_attention_bf16_pair_sme_(weight_even_high_f32x, weight_odd_high_f32x));
        }
        running_sum_low_f32x = svmad_f32_x(predicate_all_b32x, running_sum_low_f32x, correction_low_f32x,
                                           panel_sum_low_f32x);
        running_sum_high_f32x = svmad_f32_x(predicate_all_b32x, running_sum_high_f32x, correction_high_f32x,
                                            panel_sum_high_f32x);

        for (nk_size_t channel_tile_idx = 0; channel_tile_idx < channel_tiles; channel_tile_idx += 2) {
            int const has_second_tile = channel_tile_idx + 1 < channel_tiles;
            nk_u8_t const *values_tile0 = values_plane + channel_tile_idx * value_tile_bytes;
            nk_attention_values_mxfp4_sme_streaming_(weights_panel, values_tile0, values_tile0 + value_tile_bytes,
                                                     value_scales, blocks, channel_tile_idx * tile_dimension,
                                                     panel_start / 2, panel_pairs, value_top, has_second_tile);
            nk_attention_drain_values_sme_streaming_(o_acc, channel_tile_idx, has_second_tile, correction_low_f32x,
                                                     correction_high_f32x);
        }
    }
    nk_attention_finish_block_sme_streaming_(o_acc, running_max2_low_f32x, running_max2_high_f32x, running_sum_low_f32x,
                                             running_sum_high_f32x, depth, block_rows, store_begin, store_end, 1.0f,
                                             value_exponent, output, output_stride_floats, log_sum_exp,
                                             log_sum_exp_stride);
}

/**
 *  @brief Streaming attention core for the BF16-compute dtypes (raw BF16, E4M3 widened at the query
 *      loads): the whole task loop runs inside one ZA context.
 *
 *  Per head, per segment the window's query rows reach, and per query block of two row-tiles, the
 *  ZA0 transpose pair-interleaves the block's query rows once into a scratch of MOPA operand
 *  vectors, reused across every KV panel of @c nk_attention_block_bf16_sme_streaming_.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_b16_sme_streaming_(                       //
    void const *queries, nk_size_t element_bytes, void const *key_value_packed, nk_f32_t *output,   //
    nk_f32_t *log_sum_exp, nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,   //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2;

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
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // fold log2e: softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    // Scratch sized for SVL ≤ 512 (tile dimension ≤ 16) and depth ≤ 256; the entry points
    // route larger shapes to serial.
    nk_align_(64) nk_u16_t queries_packed[2][(nk_attention_max_depth_sme_k / 2) * 2 * nk_attention_max_tile_sme_k];
    svbool_t const predicate_all_b32x = svptrue_b32();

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
            nk_size_t const plane_bytes = position_count_padded * depth_padded * sizeof(nk_u16_t);
            nk_size_t const key_value_head_idx = head_idx / head_group_size;
            nk_u16_t const *keys_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                            key_value_head_idx * plane_bytes);
            nk_u16_t const *values_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                              (key_value_head_count + key_value_head_idx) *
                                                                  plane_bytes);

            // Blocks keep the segment's own grid, as their panels end at the last row's keys.
            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity;
                 row_block_start < row_end; row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_count - row_block_start < block_rows_capacity)
                                                 ? row_count - row_block_start
                                                 : block_rows_capacity;

                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = (block_rows > tile_row_start)
                                                        ? ((block_rows - tile_row_start < tile_dimension)
                                                               ? block_rows - tile_row_start
                                                               : tile_dimension)
                                                        : 0;
                    for (nk_size_t depth_batch_start = 0; depth_batch_start < depth_pairs;
                         depth_batch_start += tile_dimension) {
                        svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(depth_batch_start, depth_pairs);
                        nk_size_t const batch_size = svcntp_b32(svptrue_b32(), batch_predicate_b32x);
                        svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                        for (nk_size_t row_in_tile = 0; row_in_tile < rows_to_stage; row_in_tile++) {
                            char const *row_ptr = (char const *)queries +
                                                  (query_first + row_block_start + tile_row_start + row_in_tile) *
                                                      query_stride +
                                                  (head_idx * depth + depth_batch_start * 2) * element_bytes;
                            svbool_t const depth_predicate_b16x = svwhilelt_b16_u64(depth_batch_start * 2, depth);
                            svuint16_t row_u16x;
                            if (element_bytes == sizeof(nk_u16_t))
                                row_u16x = svld1_u16(depth_predicate_b16x, (nk_u16_t const *)row_ptr);
                            else
                                row_u16x = nk_attention_e4m3_to_bf16_sme_(
                                    depth_predicate_b16x,
                                    svld1_u8(svwhilelt_b8_u64(depth_batch_start * 2, depth), (nk_u8_t const *)row_ptr));
                            svwrite_hor_za32_f32_m(0, (uint32_t)row_in_tile, batch_predicate_b32x,
                                                   svreinterpret_f32_u16(row_u16x));
                        }
                        for (nk_size_t depth_step = 0; depth_step < batch_size; depth_step++) {
                            svfloat32_t column_f32x = svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0,
                                                                            (uint32_t)depth_step);
                            svst1_f32(predicate_all_b32x,
                                      (float32_t *)(queries_packed[row_tile_idx] +
                                                    (depth_batch_start + depth_step) * vector_elements),
                                      column_f32x);
                        }
                    }
                }

                nk_size_t const block_token = query_first + row_block_start;
                nk_attention_block_bf16_sme_streaming_(
                    queries_packed[0], queries_packed[1], keys_plane, values_plane, depth, position_count,
                    slot_positions, band, first_position + (nk_i64_t)row_block_start, block_rows,
                    row_begin > row_block_start ? row_begin - row_block_start : 0, row_end - row_block_start, scale2,
                    1.0f, 0, output + block_token * output_stride_floats + head_idx * depth, output_stride_floats,
                    log_sum_exp ? log_sum_exp + block_token * head_count + head_idx : NUMKONG_NULL, head_count);
            }
        }
    }
}

/** The F16 twin of @c nk_attention_packed_b16_sme_streaming_, staging raw F16 query rows for
 *  @c nk_attention_block_f16_sme_streaming_. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_f16_sme_streaming_(                       //
    nk_f16_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                          //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2, staged_pairs = nk_size_divide_round_up_(depth, 2);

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
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t queries_packed[2][(nk_attention_max_depth_sme_k / 2) * 2 * nk_attention_max_tile_sme_k];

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
            nk_size_t const plane_bytes = position_count_padded * depth_padded * sizeof(nk_u16_t);
            nk_size_t const key_value_head_idx = head_idx / head_group_size;
            nk_u16_t const *keys_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                            key_value_head_idx * plane_bytes);
            nk_u16_t const *values_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                              (key_value_head_count + key_value_head_idx) *
                                                                  plane_bytes);

            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity;
                 row_block_start < row_end; row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_count - row_block_start < block_rows_capacity)
                                                 ? row_count - row_block_start
                                                 : block_rows_capacity;
                nk_size_t const block_token = query_first + row_block_start;
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = block_rows <= tile_row_start ? 0
                                                    : block_rows - tile_row_start < tile_dimension
                                                        ? block_rows - tile_row_start
                                                        : tile_dimension;
                    nk_stage_panel_b16_sme_((nk_u16_t const *)queries, query_stride, block_token + tile_row_start,
                                            rows_to_stage, head_idx * depth, depth, queries_packed[row_tile_idx]);
                    for (nk_size_t step = staged_pairs; step < depth_pairs; step++)
                        svst1_u16(svptrue_b16(), queries_packed[row_tile_idx] + step * vector_elements, svdup_u16(0));
                }
                nk_attention_block_f16_sme_streaming_(
                    queries_packed[0], queries_packed[1], keys_plane, values_plane, depth, position_count,
                    slot_positions, band, first_position + (nk_i64_t)row_block_start, block_rows,
                    row_begin > row_block_start ? row_begin - row_block_start : 0, row_end - row_block_start, scale2,
                    1.0f, 0, output + block_token * output_stride_floats + head_idx * depth, output_stride_floats,
                    log_sum_exp ? log_sum_exp + block_token * head_count + head_idx : NUMKONG_NULL, head_count);
            }
        }
    }
}

/** Streaming pack core for NVFP4 key and value planes of byte codes and UE4M3 block scales,
 *  zeroed, then written a position tile at a time by
 *  @c nk_attention_write_keys_nvfp4_sme_streaming_ and its value twin. Tensor scales stay in the
 *  header, which the caller writes. */
NUMKONG_OUTLINED void nk_attention_pack_nvfp4_sme_streaming_(                                            //
    nk_cross_operand_t keys, nk_cross_operand_t values, nk_size_t key_value_head_count, nk_size_t depth, //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count,                   //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,         //
    nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), vector_bytes = svcntb();
    nk_size_t const unit_bytes = nk_attention_unit_bytes_nvfp4_sme_(depth, tile_dimension);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, vector_elements,
                unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), vector_elements);
        nk_size_t const plane_bytes = positions_padded * unit_bytes;
        nk_u8_t *keys_plane = (nk_u8_t *)payload_base + payload_offset + key_value_head_idx * plane_bytes;
        nk_u8_t *values_plane = (nk_u8_t *)payload_base + payload_offset +
                                (key_value_head_count + key_value_head_idx) * plane_bytes;
        for (nk_size_t byte_index = 0; byte_index < plane_bytes; byte_index += vector_bytes) {
            svbool_t const bytes_b8x = svwhilelt_b8_u64(byte_index, plane_bytes);
            svst1_u8(bytes_b8x, keys_plane + byte_index, svdup_n_u8(0));
            svst1_u8(bytes_b8x, values_plane + byte_index, svdup_n_u8(0));
        }
        nk_u8_t const *key_codes = (nk_u8_t const *)keys.elements + position_first * key_stride +
                                   key_value_head_idx * depth / 2;
        nk_u8_t const *key_scales = keys.scales + position_first * keys.scales_stride + key_value_head_idx * depth / 16;
        nk_u8_t const *value_codes = (nk_u8_t const *)values.elements + position_first * value_stride +
                                     key_value_head_idx * depth / 2;
        nk_u8_t const *value_scales = values.scales + position_first * values.scales_stride +
                                      key_value_head_idx * depth / 16;
        for (nk_size_t position_start = 0; position_start < position_count; position_start += tile_dimension) {
            nk_size_t const position_end = nk_min_of_two(position_count, position_start + tile_dimension);
            nk_attention_write_keys_nvfp4_sme_streaming_(
                key_codes + position_start * key_stride, key_stride, key_scales + position_start * keys.scales_stride,
                keys.scales_stride, position_start, position_end, depth, keys_plane);
        }
        nk_attention_write_values_nvfp4_sme_streaming_(value_codes, value_stride, value_scales, values.scales_stride, 0,
                                                       position_count, depth, positions_padded, values_plane);
    }
}

/** The NVFP4 twin of @c nk_attention_packed_f16_sme_streaming_: query rows stage times their block
 *  scales as exact F16, scores multiply by @p scale2 with both tensor scales folded in, and the
 *  normalization carries the @p value_scale tensor scale. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_nvfp4_sme_streaming_(                        //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_f32_t value_scale, nk_diagonal_band_t band, nk_size_t tasks_begin,                              //
    nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2, staged_pairs = nk_size_divide_round_up_(depth, 2);
    nk_size_t const unit_bytes = nk_attention_unit_bytes_nvfp4_sme_(depth, tile_dimension);

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0 && depth % 16 == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t queries_packed[2][(nk_attention_max_depth_sme_k / 2) * 2 * nk_attention_max_tile_sme_k];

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
            nk_size_t const plane_bytes = position_count_padded * unit_bytes;
            nk_size_t const key_value_head_idx = head_idx / head_group_size;
            nk_u8_t const *keys_plane = (nk_u8_t const *)payload_base + payload_offsets[segment_idx] +
                                        key_value_head_idx * plane_bytes;
            nk_u8_t const *values_plane = (nk_u8_t const *)payload_base + payload_offsets[segment_idx] +
                                          (key_value_head_count + key_value_head_idx) * plane_bytes;

            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity;
                 row_block_start < row_end; row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_count - row_block_start < block_rows_capacity)
                                                 ? row_count - row_block_start
                                                 : block_rows_capacity;
                nk_size_t const block_token = query_first + row_block_start;
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = block_rows <= tile_row_start ? 0
                                                    : block_rows - tile_row_start < tile_dimension
                                                        ? block_rows - tile_row_start
                                                        : tile_dimension;
                    nk_stage_panel_nvfp4_sme_(queries, query_stride, block_token + tile_row_start, rows_to_stage,
                                              head_idx * depth, depth, queries_packed[row_tile_idx]);
                    for (nk_size_t step = staged_pairs; step < depth_pairs; step++)
                        svst1_u16(svptrue_b16(), queries_packed[row_tile_idx] + step * vector_elements, svdup_u16(0));
                }
                nk_attention_block_nvfp4_sme_streaming_(
                    queries_packed[0], queries_packed[1], keys_plane, values_plane, depth, position_count,
                    slot_positions, band, first_position + (nk_i64_t)row_block_start, block_rows,
                    row_begin > row_block_start ? row_begin - row_block_start : 0, row_end - row_block_start, scale2,
                    value_scale, 0, output + block_token * output_stride_floats + head_idx * depth,
                    output_stride_floats,
                    log_sum_exp ? log_sum_exp + block_token * head_count + head_idx : NUMKONG_NULL, head_count);
            }
        }
    }
}

/** BF16 bits of @p count E2M1 elements from dim @p first of one row of @p codes, moved by
 *  @p exponent_shift binades either way: the shift adds to the nonzero table entries, where the
 *  saturating decrement of @c nk_load_mx_e2m1_sme_ would zero the blocks a plane base raises. */
NUMKONG_INLINE svuint16_t nk_attention_load_mx_e2m1_sme_(nk_u8_t const *codes, nk_size_t first, nk_size_t count,
                                                         nk_i32_t exponent_shift) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b8x = svptrue_b8(), predicate_all_b16x = svptrue_b16();
    nk_u16_t const shift_bits = (nk_u16_t)(exponent_shift * 128);
    svuint16x2_t const table_u16x = nk_table16_u16_sme_(nk_mxfp4_table_data_sme_);
    svuint16_t const first_entries_u16x = svget2_u16(table_u16x, 0);
    svuint16_t const second_entries_u16x = svget2_u16(table_u16x, 1);
    svuint16x2_t const shifted_u16x = svcreate2_u16(
        svadd_n_u16_m(svcmpne_n_u16(predicate_all_b16x, first_entries_u16x, 0), first_entries_u16x, shift_bits),
        svadd_n_u16_m(svcmpne_n_u16(predicate_all_b16x, second_entries_u16x, 0), second_entries_u16x, shift_bits));
    svuint8_t const pairs_u8x = svld1_u8(svwhilelt_b8_u64(0, count / 2), codes + first / 2);
    svuint8_t const nibbles_u8x = svzip1_u8(svand_n_u8_x(predicate_all_b8x, pairs_u8x, 0x0F),
                                            svlsr_n_u8_x(predicate_all_b8x, pairs_u8x, 4));
    return svtbl2_u16(shifted_u16x, svunpklo_u16(nibbles_u8x));
}

/** MXFP4 dims as BF16 rebased by @p base, as @c nk_decode_row_mxfp4_sme_ decodes them through
 *  @c nk_attention_load_mx_e2m1_sme_. */
NUMKONG_INLINE svuint16_t nk_attention_decode_row_mxfp4_sme_(nk_u8_t const *codes, nk_u8_t const *scales,
                                                             nk_size_t first, nk_size_t count,
                                                             nk_i32_t base) NUMKONG_STREAMING_ {
    svuint16_t row_u16x = svdup_n_u16(0);
    for (nk_size_t piece = 0; piece < count; piece += 32) {
        nk_size_t const piece_count = count - piece < 32 ? count - piece : 32;
        nk_u8_t const scale = scales[(first + piece) / 32];
        svuint16_t const piece_u16x = nk_mx_block_sme_(
            nk_attention_load_mx_e2m1_sme_(codes, first + piece, piece_count, nk_mx_shift_sme_(scale, base)), scale,
            piece_count);
        row_u16x = svsplice_u16(svwhilelt_b16_u64(0, piece), row_u16x, piece_u16x);
    }
    return row_u16x;
}

/** Stages MXFP4 rows as @c nk_stage_panel_mxfp4_sme_ does, decoding through
 *  @c nk_attention_decode_row_mxfp4_sme_. */
NUMKONG_OUTLINED void nk_attention_stage_panel_mxfp4_sme_(nk_cross_operand_t operand, nk_size_t row_stride,
                                                          nk_size_t row_first, nk_size_t rows, nk_size_t depth_first,
                                                          nk_size_t depth, nk_i32_t const *bases,
                                                          nk_u16_t *panel) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const vector_elements = svcnth();
    svbool_t const predicate_all_b32x = svptrue_b32();
    for (nk_size_t dims = 0; dims < depth; dims += vector_elements) {
        nk_size_t const count = depth - dims < vector_elements ? depth - dims : vector_elements;
        svzero_mask_za(nk_sme_zero_za32_tile_0_k);
        for (nk_size_t row = 0; row < rows; ++row) {
            nk_size_t const row_index = row_first + row;
            svuint16_t const row_u16x = nk_attention_decode_row_mxfp4_sme_(
                (nk_u8_t const *)operand.elements + row_index * row_stride,
                operand.scales + row_index * operand.scales_stride, depth_first + dims, count, bases[row]);
            svwrite_hor_za32_u32_m(0, (uint32_t)row, predicate_all_b32x, svreinterpret_u32_u16(row_u16x));
        }
        nk_store_panel_steps_sme_(panel, dims / 2, nk_size_divide_round_up_(count, 2));
    }
}

/** The base-2 score multiplier of @p block_rows MX query rows, of @p blocks UE8M0 scale codes each,
 *  @p scales_stride bytes apart, over planes at @p key_exponent and @p value_exponent: @p scale2
 *  times 2 to the block's base, stored to @p query_base, plus the key plane's. Zero sends the block
 *  to the exact path, for a raw plane, a block wider than the window or an abnormal multiplier. */
NUMKONG_INLINE nk_f32_t nk_attention_block_scale2_sme_(nk_u8_t const *scales, nk_size_t scales_stride,
                                                       nk_size_t block_rows, nk_size_t blocks, nk_i8_t key_exponent,
                                                       nk_i8_t value_exponent, nk_f32_t scale2,
                                                       nk_i32_t *query_base) NUMKONG_STREAMABLE_ {
    if (key_exponent == nk_attention_raw_plane_k || value_exponent == nk_attention_raw_plane_k) return 0;
    nk_i8_t const query_exponent = nk_attention_plane_exponent_ue8m0_(scales, scales_stride, block_rows, blocks);
    if (query_exponent == nk_attention_raw_plane_k) return 0;
    *query_base = nk_attention_plane_base_serial_(query_exponent);
    nk_fui32_t multiplier;
    multiplier.f = nk_scale_f32_serial_(scale2, *query_base + nk_attention_plane_base_serial_(key_exponent));
    nk_u32_t const biased_exponent = (multiplier.u >> 23) & 0xFF;
    return biased_exponent != 0 && biased_exponent != 0xFF ? multiplier.f : 0;
}

/** @p scale2 times 2 to the headroom the plane bases keep below their largest exponents, for MXFP4
 *  byte-code keys, which decode against their plane's largest scale code instead. */
NUMKONG_INLINE nk_f32_t nk_attention_key_lift_mxfp4_sme_(nk_f32_t scale2) NUMKONG_STREAMABLE_ {
    return nk_scale_f32_serial_(scale2, nk_cross_scaled_headroom_k);
}

/** The rebasing exponent an MX plane at entry @p exponent stages under: its base, or
 *  @c nk_sme_unfolded_base_k for raw planes, whose elements stay unscaled. */
NUMKONG_INLINE nk_i32_t nk_attention_fold_base_sme_(nk_i8_t exponent) NUMKONG_STREAMABLE_ {
    return exponent == nk_attention_raw_plane_k ? nk_sme_unfolded_base_k : nk_attention_plane_base_serial_(exponent);
}

/** The elements of position @p position of an MX key plane folded under @p base, as F32 into
 *  @p elements: its lanes in the tile layout of @c nk_attention_pack_b16_sme_streaming_, each
 *  block's fold undone by the position's scale codes @p scales. Runs outside streaming mode, so
 *  @p tile_dimension stands in for <tt>svcntw()</tt>. */
NUMKONG_INLINE nk_f32_t const *nk_attention_key_elements_sme_(nk_byte_t const *keys_plane, nk_u8_t const *scales,
                                                              nk_i32_t base, nk_size_t tile_dimension, nk_size_t depth,
                                                              nk_size_t position, nk_f32_t *elements) {
    nk_size_t const vector_elements = 2 * tile_dimension;
    nk_bf16_t const *pairs = (nk_bf16_t const *)keys_plane + (position / tile_dimension * depth / 2) * vector_elements +
                             position % tile_dimension * 2;
    for (nk_size_t dimension = 0; dimension < depth; dimension++) {
        nk_bf16_to_f32_serial_(pairs + dimension / 2 * vector_elements + dimension % 2, elements + dimension);
        elements[dimension] = nk_scale_f32_serial_(elements[dimension],
                                                   -nk_mx_shift_sme_(scales[dimension / 32], base));
    }
    return elements;
}

/** The elements of position @p position of an MX value plane, like
 *  @c nk_attention_key_elements_sme_: lanes come from the transposed layout, @p position_pairs
 *  pairs per channel tile. */
NUMKONG_INLINE nk_f32_t const *nk_attention_value_elements_sme_(nk_byte_t const *values_plane, nk_u8_t const *scales,
                                                                nk_i32_t base, nk_size_t tile_dimension,
                                                                nk_size_t depth, nk_size_t position_pairs,
                                                                nk_size_t position, nk_f32_t *elements) {
    nk_size_t const vector_elements = 2 * tile_dimension;
    nk_bf16_t const *pairs = (nk_bf16_t const *)values_plane + position / 2 * vector_elements + position % 2;
    for (nk_size_t channel = 0; channel < depth; channel++) {
        nk_bf16_to_f32_serial_(
            pairs + channel / tile_dimension * position_pairs * vector_elements + channel % tile_dimension * 2,
            elements + channel);
        elements[channel] = nk_scale_f32_serial_(elements[channel], -nk_mx_shift_sme_(scales[channel / 32], base));
    }
    return elements;
}

/** Copies @p rows rows of @p blocks UE8M0 scale codes, @p scales_stride bytes apart, into rows of
 *  @p blocks bytes at @p scale_rows. */
NUMKONG_OUTLINED void nk_attention_copy_scale_rows_sme_streaming_(nk_u8_t const *scales, nk_size_t scales_stride,
                                                                  nk_size_t rows, nk_size_t blocks,
                                                                  nk_u8_t *scale_rows) NUMKONG_STREAMING_ {
    nk_size_t const vector_bytes = svcntb();
    for (nk_size_t row = 0; row < rows; row++)
        for (nk_size_t block = 0; block < blocks; block += vector_bytes) {
            svbool_t const blocks_b8x = svwhilelt_b8_u64(block, blocks);
            svst1_u8(blocks_b8x, scale_rows + row * blocks + block,
                     svld1_u8(blocks_b8x, scales + row * scales_stride + block));
        }
}

/*  The cached raw row the serial MX helpers read, codes then the @p depth / 32 scale codes
 *  @p scales, from @p depth element values @p elements, which every code holds exactly. */

/** MXFP6 E2M3 raw row. */
NUMKONG_INLINE nk_u8_t const *nk_attention_raw_row_mxfp6e2m3_sme_(nk_f32_t const *elements, nk_u8_t const *scales,
                                                                  nk_size_t depth, nk_u8_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        nk_f32_to_e2m3_serial_(elements + index, (nk_e2m3_t *)row + index);
    nk_attention_copy_scale_rows_sme_streaming_(scales, 0, 1, depth / 32, row + depth);
    return row;
}

/** MXFP6 E3M2 raw row. */
NUMKONG_INLINE nk_u8_t const *nk_attention_raw_row_mxfp6e3m2_sme_(nk_f32_t const *elements, nk_u8_t const *scales,
                                                                  nk_size_t depth, nk_u8_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        nk_f32_to_e3m2_serial_(elements + index, (nk_e3m2_t *)row + index);
    nk_attention_copy_scale_rows_sme_streaming_(scales, 0, 1, depth / 32, row + depth);
    return row;
}

/** MXFP8 E4M3 raw row. */
NUMKONG_INLINE nk_u8_t const *nk_attention_raw_row_mxfp8e4m3_sme_(nk_f32_t const *elements, nk_u8_t const *scales,
                                                                  nk_size_t depth, nk_u8_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        nk_f32_to_e4m3_serial_(elements + index, (nk_e4m3_t *)row + index);
    nk_attention_copy_scale_rows_sme_streaming_(scales, 0, 1, depth / 32, row + depth);
    return row;
}

/** MXFP8 E5M2 raw row. */
NUMKONG_INLINE nk_u8_t const *nk_attention_raw_row_mxfp8e5m2_sme_(nk_f32_t const *elements, nk_u8_t const *scales,
                                                                  nk_size_t depth, nk_u8_t *row) {
    for (nk_size_t index = 0; index < depth; index++)
        nk_f32_to_e5m2_serial_(elements + index, (nk_e5m2_t *)row + index);
    nk_attention_copy_scale_rows_sme_streaming_(scales, 0, 1, depth / 32, row + depth);
    return row;
}

/** Moves the first @p positions positions of an MX plane from entry @p from to entry @p to in
 *  place, each lane by the difference of its block's shifts under the two bases: a power of
 *  two for the whole plane while it stays in the window, its scale rows @p scale_rows
 *  unfolding it when it leaves. Keys lie in the key tile layout, values in the value one of a
 *  plane of @p positions_padded. */
NUMKONG_INLINE void nk_attention_refold_plane_sme_(nk_u16_t *plane, nk_u8_t const *scale_rows, nk_i8_t from, nk_i8_t to,
                                                   nk_size_t positions, nk_size_t depth, nk_size_t positions_padded,
                                                   int keys) {
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = 2 * tile_dimension, blocks = depth / 32;
    nk_i32_t const from_base = nk_attention_fold_base_sme_(from), to_base = nk_attention_fold_base_sme_(to);
    for (nk_size_t position = 0; position < positions; position++)
        for (nk_size_t dimension = 0; dimension < depth; dimension++) {
            nk_u8_t const scale = scale_rows[position * blocks + dimension / 32];
            nk_size_t const lane = keys ? (position / tile_dimension * depth / 2 + dimension / 2) * vector_elements +
                                              position % tile_dimension * 2 + dimension % 2
                                        : (dimension / tile_dimension * positions_padded / 2 + position / 2) *
                                                  vector_elements +
                                              dimension % tile_dimension * 2 + position % 2;
            nk_fui32_t value;
            value.u = (nk_u32_t)plane[lane] << 16;
            value.f = nk_scale_f32_serial_(value.f,
                                           nk_mx_shift_sme_(scale, to_base) - nk_mx_shift_sme_(scale, from_base));
            plane[lane] = (nk_u16_t)(value.u >> 16);
        }
}

/** Scale code of block @p block of position @p position in an MXFP4 key plane, or in a value
 *  plane of @p positions_padded positions when not @p keys. */
NUMKONG_INLINE nk_u8_t nk_attention_plane_scale_mxfp4_sme_(nk_u8_t const *plane, int keys, nk_size_t tile_dimension,
                                                           nk_size_t depth, nk_size_t positions_padded,
                                                           nk_size_t position, nk_size_t block) NUMKONG_STREAMABLE_ {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension), blocks = depth / 32;
    if (keys)
        return plane[position / tile_dimension * tile_dimension * (depth_padded + blocks) +
                     depth_padded * tile_dimension + block * tile_dimension + position % tile_dimension];
    return plane[depth_padded * positions_padded + (position / 2 * blocks + block) * 2 + position % 2];
}

/** Code of element @p index of position @p position in an MXFP4 key plane, or in a value plane of
 *  @p positions_padded positions when not @p keys. */
NUMKONG_INLINE nk_u8_t nk_attention_plane_code_mxfp4_sme_(nk_u8_t const *plane, int keys, nk_size_t tile_dimension,
                                                          nk_size_t depth, nk_size_t positions_padded,
                                                          nk_size_t position, nk_size_t index) NUMKONG_STREAMABLE_ {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension), blocks = depth / 32;
    if (keys)
        return plane[position / tile_dimension * tile_dimension * (depth_padded + blocks) +
                     index / 2 * 2 * tile_dimension + position % tile_dimension * 2 + index % 2];
    return plane[index / tile_dimension * positions_padded * tile_dimension + position / 2 * 2 * tile_dimension +
                 index % tile_dimension * 2 + position % 2];
}

/** The plane-exponent entry of the first @p positions positions of an MXFP4 plane, as
 *  @c nk_attention_plane_exponent_ue8m0_ gives it over their scale codes. */
NUMKONG_INLINE nk_i8_t nk_attention_plane_entry_mxfp4_sme_(nk_u8_t const *plane, int keys, nk_size_t tile_dimension,
                                                           nk_size_t depth, nk_size_t positions_padded,
                                                           nk_size_t positions) NUMKONG_STREAMABLE_ {
    nk_i32_t low = 255, high = 0;
    for (nk_size_t position = 0; position < positions; position++)
        for (nk_size_t block = 0; block < depth / 32; block++) {
            nk_i32_t const code = nk_attention_plane_scale_mxfp4_sme_(plane, keys, tile_dimension, depth,
                                                                      positions_padded, position, block);
            if (code == 255) return nk_attention_raw_plane_k;
            if (code != 0) low = code < low ? code : low, high = code > high ? code : high;
        }
    if (low > high) return 0;
    return (nk_i8_t)(high - low > nk_attention_plane_window_k ? nk_attention_raw_plane_k : high - 127);
}

/** The cached raw MXFP4 row of position @p position of a key or value plane, codes as nibbles
 *  then the scale codes, into @p row, as the serial score and plane helpers read it. */
NUMKONG_INLINE nk_u8_t const *nk_attention_raw_row_mxfp4_sme_(nk_u8_t const *plane, int keys, nk_size_t tile_dimension,
                                                              nk_size_t depth, nk_size_t positions_padded,
                                                              nk_size_t position, nk_u8_t *row) {
    for (nk_size_t pair = 0; pair < depth / 2; pair++)
        row[pair] = (nk_u8_t)(nk_attention_plane_code_mxfp4_sme_(plane, keys, tile_dimension, depth, positions_padded,
                                                                 position, 2 * pair) |
                              nk_attention_plane_code_mxfp4_sme_(plane, keys, tile_dimension, depth, positions_padded,
                                                                 position, 2 * pair + 1)
                                  << 4);
    for (nk_size_t block = 0; block < depth / 32; block++)
        row[depth / 2 + block] = nk_attention_plane_scale_mxfp4_sme_(plane, keys, tile_dimension, depth,
                                                                     positions_padded, position, block);
    return row;
}

/**
 *  @brief Streaming pack core for MXFP4 key and value planes of byte codes and raw UE8M0 block
 *      scales, laid out by @c nk_attention_write_keys_mxfp4_sme_streaming_ and its value twin,
 *      zeroed first, and each plane's entry in the plane-exponent table.
 *
 *  The byte-code kernels skip raw planes' blocks, which the exact path recomputes from their bytes.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_pack_mxfp4_sme_streaming_(                            //
    nk_cross_operand_t keys, nk_cross_operand_t values, nk_size_t key_value_head_count, nk_size_t depth, //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count,                   //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,         //
    nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), vector_bytes = svcntb();
    nk_size_t const unit_bytes = nk_attention_unit_bytes_mxfp4_sme_(depth, tile_dimension), blocks = depth / 32;
    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                           unit_bytes, key_offsets, segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, vector_elements,
                unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), vector_elements);
        nk_size_t const plane_bytes = positions_padded * unit_bytes;
        nk_u8_t *keys_plane = (nk_u8_t *)payload_base + payload_offset + key_value_head_idx * plane_bytes;
        nk_u8_t *values_plane = (nk_u8_t *)payload_base + payload_offset +
                                (key_value_head_count + key_value_head_idx) * plane_bytes;
        for (nk_size_t byte_index = 0; byte_index < plane_bytes; byte_index += vector_bytes) {
            svbool_t const bytes_b8x = svwhilelt_b8_u64(byte_index, plane_bytes);
            svst1_u8(bytes_b8x, keys_plane + byte_index, svdup_n_u8(0));
            svst1_u8(bytes_b8x, values_plane + byte_index, svdup_n_u8(0));
        }
        nk_u8_t const *key_codes = (nk_u8_t const *)keys.elements + position_first * key_stride +
                                   key_value_head_idx * depth / 2;
        nk_u8_t const *key_scales = keys.scales + position_first * keys.scales_stride + key_value_head_idx * blocks;
        nk_u8_t const *value_codes = (nk_u8_t const *)values.elements + position_first * value_stride +
                                     key_value_head_idx * depth / 2;
        nk_u8_t const *value_scales = values.scales + position_first * values.scales_stride +
                                      key_value_head_idx * blocks;
        plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx] =
            nk_attention_plane_exponent_ue8m0_(key_scales, keys.scales_stride, position_count, blocks);
        plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx] =
            nk_attention_plane_exponent_ue8m0_(value_scales, values.scales_stride, position_count, blocks);
        for (nk_size_t position_start = 0; position_start < position_count; position_start += tile_dimension)
            nk_attention_write_keys_mxfp4_sme_streaming_(
                key_codes + position_start * key_stride, key_stride, key_scales + position_start * keys.scales_stride,
                keys.scales_stride, position_start, nk_min_of_two(position_count, position_start + tile_dimension),
                depth, keys_plane);
        nk_attention_write_values_mxfp4_sme_streaming_(value_codes, value_stride, value_scales, values.scales_stride, 0,
                                                       position_count, depth, positions_padded, values_plane);
    }
}

/** The MXFP4 twin of @c nk_attention_packed_nvfp4_sme_streaming_: each query block stages as BF16
 *  under its own base, and @c nk_attention_block_scale2_sme_ folds both bases into the score
 *  multiplier, or leaves the block to @c nk_attention_packed_exact_mxfp4_sme_; the value base
 *  scales the normalization. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_mxfp4_sme_streaming_(                        //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const unit_bytes = nk_attention_unit_bytes_mxfp4_sme_(depth, tile_dimension), blocks = depth / 32;
    nk_unused_(depth_padded);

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
                                         key_value_head_count, vector_elements, unit_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t queries_packed[2][(nk_attention_max_depth_sme_k / 2) * 2 * nk_attention_max_tile_sme_k];
    nk_i32_t bases[nk_attention_max_tile_sme_k];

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
            nk_size_t const plane_bytes = position_count_padded * unit_bytes;
            nk_u8_t const *keys_plane = (nk_u8_t const *)payload_base + payload_offsets[segment_idx] +
                                        key_value_head_idx * plane_bytes;
            nk_u8_t const *values_plane = (nk_u8_t const *)payload_base + payload_offsets[segment_idx] +
                                          (key_value_head_count + key_value_head_idx) * plane_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];

            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity;
                 row_block_start < row_end; row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_count - row_block_start < block_rows_capacity)
                                                 ? row_count - row_block_start
                                                 : block_rows_capacity;
                nk_size_t const block_token = query_first + row_block_start;
                nk_i32_t query_base = 0;
                nk_f32_t const block_scale2 = nk_attention_block_scale2_sme_(
                    queries.scales + block_token * queries.scales_stride + head_idx * blocks, queries.scales_stride,
                    block_rows, blocks, key_exponent, value_exponent, nk_attention_key_lift_mxfp4_sme_(scale2),
                    &query_base);
                if (block_scale2 == 0) continue;
                for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = query_base;
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = block_rows <= tile_row_start ? 0
                                                    : block_rows - tile_row_start < tile_dimension
                                                        ? block_rows - tile_row_start
                                                        : tile_dimension;
                    nk_attention_stage_panel_mxfp4_sme_(queries, query_stride, block_token + tile_row_start,
                                                        rows_to_stage, head_idx * depth, depth, bases,
                                                        queries_packed[row_tile_idx]);
                }
                nk_attention_block_mxfp4_sme_streaming_(
                    queries_packed[0], queries_packed[1], keys_plane, values_plane, depth, position_count,
                    slot_positions, band, first_position + (nk_i64_t)row_block_start, block_rows,
                    row_begin > row_block_start ? row_begin - row_block_start : 0, row_end - row_block_start,
                    block_scale2, (nk_u16_t)(key_exponent + 127), (nk_u16_t)(value_exponent + 127), value_exponent,
                    output + block_token * output_stride_floats + head_idx * depth, output_stride_floats,
                    log_sum_exp ? log_sum_exp + block_token * head_count + head_idx : NUMKONG_NULL, head_count);
            }
        }
    }
}

/** One key and one value plane of an MX cache as the exact path reads them back: tile lanes
 *  folded under their fold bases, the scale rows that undo the fold, and the plane-exponent
 *  entries the serial helpers rebase by. */
typedef struct {
    nk_byte_t const *keys_plane;
    nk_byte_t const *values_plane;
    nk_u8_t const *key_scales;
    nk_u8_t const *value_scales;
    nk_i32_t key_fold, value_fold, value_base;
    nk_i8_t key_exponent, value_exponent;
    nk_size_t tile_dimension, depth, position_pairs;
} nk_attention_exact_planes_sme_t;

/** One exact MXFP4 query row of @p query_codes and @p query_scales against positions
 *  @p key_begin up to @p key_end of @p planes into @p output_row, as
 *  @c nk_attention_packed_mxfp4_serial_ computes it, and its log-sum-exp into @p log_sum_exp
 *  unless that is null. */
NUMKONG_INLINE void nk_attention_exact_row_mxfp4_sme_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                      nk_attention_exact_planes_sme_t const *planes,
                                                      nk_size_t key_begin, nk_size_t key_end, nk_f32_t scale2,
                                                      nk_f32_t *output_row, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, positions_padded = 2 * planes->position_pairs;
    nk_align_(64) nk_u8_t row[nk_attention_max_depth_sme_k + nk_attention_max_depth_sme_k / 32];
    nk_f32_t max2 = NUMKONG_F32_MIN;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp4_sme_(planes->keys_plane, 1, planes->tile_dimension, depth,
                                                                 positions_padded, position, row);
        nk_f32_t const scaled2 = nk_attention_score_mxfp4_serial_(query_codes, query_scales, key_row,
                                                                  planes->key_exponent, depth, scale2);
        if (scaled2 > max2) max2 = scaled2;
    }
    for (nk_size_t channel = 0; channel < depth; channel++) output_row[channel] = 0;
    nk_f32_t weights_sum = 0;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp4_sme_(planes->keys_plane, 1, planes->tile_dimension, depth,
                                                                 positions_padded, position, row);
        nk_f32_t const weight = nk_f32_exp2_serial_(
            nk_attention_score_mxfp4_serial_(query_codes, query_scales, key_row, planes->key_exponent, depth, scale2) -
            max2);
        nk_u8_t const *value_row = nk_attention_raw_row_mxfp4_sme_(planes->values_plane, 0, planes->tile_dimension,
                                                                   depth, positions_padded, position, row);
        weights_sum += weight;
        for (nk_size_t channel = 0; channel < depth; channel++)
            output_row[channel] += weight *
                                   nk_attention_plane_mxfp4_serial_(value_row, planes->value_exponent, depth, channel);
    }
    nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
    for (nk_size_t channel = 0; channel < depth; channel++)
        output_row[channel] = nk_scale_f32_serial_(output_row[channel] * inverse_sum, planes->value_base);
    if (log_sum_exp) *log_sum_exp = nk_attention_log_sum_exp_serial_(max2, weights_sum);
}

/** The exact MXFP4 rows @p row_begin up to @p row_end of a segment of @p row_count query rows
 *  from token @p query_first, for head @p head_idx of @p head_count over @p planes: the query
 *  blocks that @c nk_attention_block_scale2_sme_ sends to the exact path at the lifted
 *  multiplier the byte-code kernel tests, each row through
 *  @c nk_attention_exact_row_mxfp4_sme_. */
NUMKONG_INLINE void nk_attention_exact_rows_mxfp4_sme_(
    nk_cross_operand_t queries, nk_size_t query_stride, nk_size_t head_idx, nk_size_t head_count, nk_size_t query_first,
    nk_size_t row_begin, nk_size_t row_end, nk_size_t row_count, nk_diagonal_band_t band, nk_i64_t first_position,
    nk_size_t position_count, nk_attention_exact_planes_sme_t const *planes, nk_f32_t scale2, nk_f32_t *output,
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32, block_rows_capacity = 2 * planes->tile_dimension;
    for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity; row_block_start < row_end;
         row_block_start += block_rows_capacity) {
        nk_size_t const block_rows = row_count - row_block_start < block_rows_capacity ? row_count - row_block_start
                                                                                       : block_rows_capacity;
        nk_i32_t block_base = 0;
        if (nk_attention_block_scale2_sme_(
                queries.scales + (query_first + row_block_start) * queries.scales_stride + head_idx * blocks,
                queries.scales_stride, block_rows, blocks, planes->key_exponent, planes->value_exponent,
                nk_attention_key_lift_mxfp4_sme_(scale2), &block_base) != 0)
            continue;
        nk_size_t const block_end = row_block_start + block_rows < row_end ? row_block_start + block_rows : row_end;
        for (nk_size_t row = row_begin > row_block_start ? row_begin : row_block_start; row < block_end; row++) {
            nk_size_t const token = query_first + row;
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row, position_count, &key_begin, &key_end);
            nk_attention_exact_row_mxfp4_sme_(
                (nk_u8_t const *)queries.elements + token * query_stride + head_idx * depth / 2,
                queries.scales + token * queries.scales_stride + head_idx * blocks, planes, key_begin, key_end, scale2,
                output + token * output_stride_floats + head_idx * depth,
                log_sum_exp ? log_sum_exp + token * head_count + head_idx : NUMKONG_NULL);
        }
    }
}

/**
 *  @brief Recomputes outside streaming mode the MXFP4 query blocks that
 *      @c nk_attention_block_scale2_sme_ sends to the exact path, each row as
 *      @c nk_attention_packed_mxfp4_serial_ computes it.
 *
 *  Every plane serves serial's cached rows, rebuilt from its byte codes and scale codes, so the
 *  serial score and plane helpers read the rows they cache.
 */
NUMKONG_OUTLINED void nk_attention_packed_exact_mxfp4_sme_(                                            //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tile_dimension, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const unit_bytes = nk_attention_unit_bytes_mxfp4_sme_(depth, tile_dimension);
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, block_rows_capacity,
                                                                             unit_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, block_rows_capacity);
            nk_size_t const plane_bytes = position_count_padded * unit_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] + key_value_head_idx * plane_bytes;
            char const *values_plane = payload_base + payload_offsets[segment_idx] +
                                       (key_value_head_count + key_value_head_idx) * plane_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            nk_attention_exact_planes_sme_t const planes = {(nk_byte_t const *)keys_plane,
                                                            (nk_byte_t const *)values_plane,
                                                            NUMKONG_NULL,
                                                            NUMKONG_NULL,
                                                            0,
                                                            0,
                                                            value_base,
                                                            key_exponent,
                                                            value_exponent,
                                                            tile_dimension,
                                                            depth,
                                                            position_count_padded / 2};
            nk_attention_exact_rows_mxfp4_sme_(queries, query_stride, head_idx, head_count, query_first, row_begin,
                                               row_end, query_end - query_first, band, first_position, position_count,
                                               &planes, scale2, output, output_stride_floats, log_sum_exp);
        }
    }
}

/** @c nk_attention_pack_mxfp4_sme_streaming_ for MXFP6 E2M3, over the dots stager and decoder. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_pack_mxfp6e2m3_sme_streaming_(                        //
    nk_cross_operand_t keys, nk_cross_operand_t values, nk_size_t key_value_head_count, nk_size_t depth, //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count,                   //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,         //
    nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2, row_bytes = depth_padded * sizeof(nk_u16_t);
    nk_size_t const blocks = depth / 32, codes_bytes = depth;

    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                           row_bytes, key_offsets, segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_i32_t bases[nk_attention_max_tile_sme_k];
    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, vector_elements,
                row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), vector_elements);
        nk_size_t const plane_bytes = position_count_padded * row_bytes;
        nk_u16_t *keys_plane = (nk_u16_t *)(payload_base + payload_offset + key_value_head_idx * plane_bytes);
        nk_u16_t *values_plane = (nk_u16_t *)(payload_base + payload_offset +
                                              (key_value_head_count + key_value_head_idx) * plane_bytes);
        nk_u8_t const *key_scales = keys.scales + position_first * keys.scales_stride + key_value_head_idx * blocks;
        nk_u8_t const *value_scales = values.scales + position_first * values.scales_stride +
                                      key_value_head_idx * blocks;
        nk_i8_t const key_exponent = nk_attention_plane_exponent_ue8m0_(key_scales, keys.scales_stride, position_count,
                                                                        blocks);
        nk_i8_t const value_exponent = nk_attention_plane_exponent_ue8m0_(value_scales, values.scales_stride,
                                                                          position_count, blocks);
        plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx] = key_exponent;
        plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx] = value_exponent;

        {
            nk_i32_t const key_base = nk_attention_fold_base_sme_(key_exponent);
            for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = key_base;
            // Fully padded tiles still run and store the zeros the score stage expects
            for (nk_size_t position_tile_idx = 0; position_tile_idx < position_count_padded / tile_dimension;
                 position_tile_idx++) {
                nk_size_t const position_start = position_tile_idx * tile_dimension;
                nk_size_t const rows_to_pack = position_start >= position_count ? 0
                                               : position_count - position_start < tile_dimension
                                                   ? position_count - position_start
                                                   : tile_dimension;
                nk_stage_panel_mxfp6e2m3_sme_(keys, key_stride, position_first + position_start, rows_to_pack,
                                              key_value_head_idx * depth, depth, bases,
                                              keys_plane + position_tile_idx * depth_pairs * vector_elements);
            }
        }

        {
            nk_i32_t const value_base = nk_attention_fold_base_sme_(value_exponent);
            for (nk_size_t channel_tile_idx = 0; channel_tile_idx < depth_padded / tile_dimension; channel_tile_idx++) {
                nk_size_t const channel_start = channel_tile_idx * tile_dimension;
                nk_size_t const channels = depth - channel_start < tile_dimension ? depth - channel_start
                                                                                  : tile_dimension;
                nk_size_t const channel_first = key_value_head_idx * depth + channel_start;
                nk_u16_t *tile_output = values_plane + channel_tile_idx * (position_count_padded / 2) * vector_elements;
                for (nk_size_t position_pair_idx = 0; position_pair_idx < position_count_padded / 2;
                     position_pair_idx++) {
                    nk_size_t const position_even = position_pair_idx * 2, position_odd = position_even + 1;
                    svuint16_t even_u16x = svdup_u16(0), odd_u16x = svdup_u16(0);
                    if (position_even < position_count) {
                        nk_size_t const row = position_first + position_even;
                        even_u16x = nk_decode_row_mxfp6e2m3_sme_((nk_u8_t const *)values.elements + row * value_stride,
                                                                 values.scales + row * values.scales_stride,
                                                                 channel_first, channels, value_base);
                    }
                    if (position_odd < position_count) {
                        nk_size_t const row = position_first + position_odd;
                        odd_u16x = nk_decode_row_mxfp6e2m3_sme_((nk_u8_t const *)values.elements + row * value_stride,
                                                                values.scales + row * values.scales_stride,
                                                                channel_first, channels, value_base);
                    }
                    svst1_u16(svptrue_b16(), tile_output + position_pair_idx * vector_elements,
                              svzip1_u16(even_u16x, odd_u16x));
                }
            }
        }
    }
}

/** @c nk_attention_packed_mxfp4_sme_streaming_ for MXFP6 E2M3, over the dots stager. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_mxfp6e2m3_sme_streaming_(                    //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_u16_t), blocks = depth / 32;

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
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                                 row_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t queries_packed[2][(nk_attention_max_depth_sme_k / 2) * 2 * nk_attention_max_tile_sme_k];
    nk_i32_t bases[nk_attention_max_tile_sme_k];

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
            nk_size_t const plane_bytes = position_count_padded * row_bytes;
            nk_u16_t const *keys_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                            key_value_head_idx * plane_bytes);
            nk_u16_t const *values_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                              (key_value_head_count + key_value_head_idx) *
                                                                  plane_bytes);
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity;
                 row_block_start < row_end; row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_count - row_block_start < block_rows_capacity)
                                                 ? row_count - row_block_start
                                                 : block_rows_capacity;
                nk_size_t const block_token = query_first + row_block_start;
                nk_i32_t query_base = 0;
                nk_f32_t const block_scale2 = nk_attention_block_scale2_sme_(
                    queries.scales + block_token * queries.scales_stride + head_idx * blocks, queries.scales_stride,
                    block_rows, blocks, key_exponent, value_exponent, scale2, &query_base);
                if (block_scale2 == 0) continue;
                for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = query_base;
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = block_rows <= tile_row_start ? 0
                                                    : block_rows - tile_row_start < tile_dimension
                                                        ? block_rows - tile_row_start
                                                        : tile_dimension;
                    nk_stage_panel_mxfp6e2m3_sme_(queries, query_stride, block_token + tile_row_start, rows_to_stage,
                                                  head_idx * depth, depth, bases, queries_packed[row_tile_idx]);
                }
                nk_attention_block_bf16_sme_streaming_(
                    queries_packed[0], queries_packed[1], keys_plane, values_plane, depth, position_count,
                    slot_positions, band, first_position + (nk_i64_t)row_block_start, block_rows,
                    row_begin > row_block_start ? row_begin - row_block_start : 0, row_end - row_block_start,
                    block_scale2, 1.0f, value_base, output + block_token * output_stride_floats + head_idx * depth,
                    output_stride_floats,
                    log_sum_exp ? log_sum_exp + block_token * head_count + head_idx : NUMKONG_NULL, head_count);
            }
        }
    }
}

/** One exact MXFP6 E2M3 query row of @p query_codes and @p query_scales against positions
 *  @p key_begin up to @p key_end of @p planes into @p output_row, as
 *  @c nk_attention_packed_mxfp6e2m3_serial_ computes it, and its log-sum-exp into @p log_sum_exp
 *  unless that is null. */
NUMKONG_INLINE void nk_attention_exact_row_mxfp6e2m3_sme_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                          nk_attention_exact_planes_sme_t const *planes,
                                                          nk_size_t key_begin, nk_size_t key_end, nk_f32_t scale2,
                                                          nk_f32_t *output_row, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32;
    nk_align_(64) nk_f32_t elements[nk_attention_max_depth_sme_k];
    nk_align_(64) nk_u8_t row[nk_attention_max_depth_sme_k + nk_attention_max_depth_sme_k / 32];
    nk_f32_t max2 = NUMKONG_F32_MIN;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_scales = planes->key_scales + position * blocks;
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp6e2m3_sme_(
            nk_attention_key_elements_sme_(planes->keys_plane, key_scales, planes->key_fold, planes->tile_dimension,
                                           depth, position, elements),
            key_scales, depth, row);
        nk_f32_t const scaled2 = nk_attention_score_mxfp6e2m3_serial_(query_codes, query_scales, key_row,
                                                                      planes->key_exponent, depth, scale2);
        if (scaled2 > max2) max2 = scaled2;
    }
    for (nk_size_t channel = 0; channel < depth; channel++) output_row[channel] = 0;
    nk_f32_t weights_sum = 0;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_scales = planes->key_scales + position * blocks;
        nk_u8_t const *value_scales = planes->value_scales + position * blocks;
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp6e2m3_sme_(
            nk_attention_key_elements_sme_(planes->keys_plane, key_scales, planes->key_fold, planes->tile_dimension,
                                           depth, position, elements),
            key_scales, depth, row);
        nk_f32_t const weight = nk_f32_exp2_serial_(nk_attention_score_mxfp6e2m3_serial_(query_codes, query_scales,
                                                                                         key_row, planes->key_exponent,
                                                                                         depth, scale2) -
                                                    max2);
        nk_u8_t const *value_row = nk_attention_raw_row_mxfp6e2m3_sme_(
            nk_attention_value_elements_sme_(planes->values_plane, value_scales, planes->value_fold,
                                             planes->tile_dimension, depth, planes->position_pairs, position, elements),
            value_scales, depth, row);
        weights_sum += weight;
        for (nk_size_t channel = 0; channel < depth; channel++)
            output_row[channel] += weight * nk_attention_plane_mxfp6e2m3_serial_(value_row, planes->value_exponent,
                                                                                 depth, channel);
    }
    nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
    for (nk_size_t channel = 0; channel < depth; channel++)
        output_row[channel] = nk_scale_f32_serial_(output_row[channel] * inverse_sum, planes->value_base);
    if (log_sum_exp) *log_sum_exp = nk_attention_log_sum_exp_serial_(max2, weights_sum);
}

/** The exact MXFP6 E2M3 rows @p row_begin up to @p row_end of a segment of @p row_count query rows
 *  from token @p query_first, for head @p head_idx of @p head_count over @p planes: the query
 *  blocks that @c nk_attention_block_scale2_sme_ sends to the exact path, each row through
 *  @c nk_attention_exact_row_mxfp6e2m3_sme_. */
NUMKONG_INLINE void nk_attention_exact_rows_mxfp6e2m3_sme_(
    nk_cross_operand_t queries, nk_size_t query_stride, nk_size_t head_idx, nk_size_t head_count, nk_size_t query_first,
    nk_size_t row_begin, nk_size_t row_end, nk_size_t row_count, nk_diagonal_band_t band, nk_i64_t first_position,
    nk_size_t position_count, nk_attention_exact_planes_sme_t const *planes, nk_f32_t scale2, nk_f32_t *output,
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32, block_rows_capacity = 2 * planes->tile_dimension;
    for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity; row_block_start < row_end;
         row_block_start += block_rows_capacity) {
        nk_size_t const block_rows = row_count - row_block_start < block_rows_capacity ? row_count - row_block_start
                                                                                       : block_rows_capacity;
        nk_i32_t block_base = 0;
        if (nk_attention_block_scale2_sme_(
                queries.scales + (query_first + row_block_start) * queries.scales_stride + head_idx * blocks,
                queries.scales_stride, block_rows, blocks, planes->key_exponent, planes->value_exponent, scale2,
                &block_base) != 0)
            continue;
        nk_size_t const block_end = row_block_start + block_rows < row_end ? row_block_start + block_rows : row_end;
        for (nk_size_t row = row_begin > row_block_start ? row_begin : row_block_start; row < block_end; row++) {
            nk_size_t const token = query_first + row;
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row, position_count, &key_begin, &key_end);
            nk_attention_exact_row_mxfp6e2m3_sme_(
                (nk_u8_t const *)queries.elements + token * query_stride + head_idx * depth,
                queries.scales + token * queries.scales_stride + head_idx * blocks, planes, key_begin, key_end, scale2,
                output + token * output_stride_floats + head_idx * depth,
                log_sum_exp ? log_sum_exp + token * head_count + head_idx : NUMKONG_NULL);
        }
    }
}

/** @c nk_attention_packed_exact_mxfp4_sme_ for MXFP6 E2M3. */
NUMKONG_OUTLINED void nk_attention_packed_exact_mxfp6e2m3_sme_(                                        //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tile_dimension, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, block_rows_capacity,
                                                                             row_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_size_t const scales_offset = (nk_size_t)((nk_byte_t const *)plane_exponents -
                                                (nk_byte_t const *)key_value_packed) +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, block_rows_capacity);
            nk_size_t const plane_bytes = position_count_padded * row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] + key_value_head_idx * plane_bytes;
            char const *values_plane = payload_base + payload_offsets[segment_idx] +
                                       (key_value_head_count + key_value_head_idx) * plane_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
            nk_u8_t const *key_scales = nk_attention_plane_sources_serial_((void *)key_value_packed, scales_offset,
                                                                           key_value_head_count, key_offsets,
                                                                           segment_idx, key_value_head_idx, 0, blocks);
            nk_u8_t const *value_scales = nk_attention_plane_sources_serial_(
                (void *)key_value_packed, scales_offset, key_value_head_count, key_offsets, segment_idx,
                key_value_head_count + key_value_head_idx, 0, blocks);

            nk_attention_exact_planes_sme_t const planes = {(nk_byte_t const *)keys_plane,
                                                            (nk_byte_t const *)values_plane,
                                                            key_scales,
                                                            value_scales,
                                                            nk_attention_fold_base_sme_(key_exponent),
                                                            nk_attention_fold_base_sme_(value_exponent),
                                                            value_base,
                                                            key_exponent,
                                                            value_exponent,
                                                            tile_dimension,
                                                            depth,
                                                            position_count_padded / 2};
            nk_attention_exact_rows_mxfp6e2m3_sme_(
                queries, query_stride, head_idx, head_count, query_first, row_begin, row_end, query_end - query_first,
                band, first_position, position_count, &planes, scale2, output, output_stride_floats, log_sum_exp);
        }
    }
}

/** @c nk_attention_pack_mxfp4_sme_streaming_ for MXFP6 E3M2, over the dots stager and decoder. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_pack_mxfp6e3m2_sme_streaming_(                        //
    nk_cross_operand_t keys, nk_cross_operand_t values, nk_size_t key_value_head_count, nk_size_t depth, //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count,                   //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,         //
    nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2, row_bytes = depth_padded * sizeof(nk_u16_t);
    nk_size_t const blocks = depth / 32, codes_bytes = depth;

    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                           row_bytes, key_offsets, segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_i32_t bases[nk_attention_max_tile_sme_k];
    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, vector_elements,
                row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), vector_elements);
        nk_size_t const plane_bytes = position_count_padded * row_bytes;
        nk_u16_t *keys_plane = (nk_u16_t *)(payload_base + payload_offset + key_value_head_idx * plane_bytes);
        nk_u16_t *values_plane = (nk_u16_t *)(payload_base + payload_offset +
                                              (key_value_head_count + key_value_head_idx) * plane_bytes);
        nk_u8_t const *key_scales = keys.scales + position_first * keys.scales_stride + key_value_head_idx * blocks;
        nk_u8_t const *value_scales = values.scales + position_first * values.scales_stride +
                                      key_value_head_idx * blocks;
        nk_i8_t const key_exponent = nk_attention_plane_exponent_ue8m0_(key_scales, keys.scales_stride, position_count,
                                                                        blocks);
        nk_i8_t const value_exponent = nk_attention_plane_exponent_ue8m0_(value_scales, values.scales_stride,
                                                                          position_count, blocks);
        plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx] = key_exponent;
        plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx] = value_exponent;

        {
            nk_i32_t const key_base = nk_attention_fold_base_sme_(key_exponent);
            for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = key_base;
            // Fully padded tiles still run and store the zeros the score stage expects
            for (nk_size_t position_tile_idx = 0; position_tile_idx < position_count_padded / tile_dimension;
                 position_tile_idx++) {
                nk_size_t const position_start = position_tile_idx * tile_dimension;
                nk_size_t const rows_to_pack = position_start >= position_count ? 0
                                               : position_count - position_start < tile_dimension
                                                   ? position_count - position_start
                                                   : tile_dimension;
                nk_stage_panel_mxfp6e3m2_sme_(keys, key_stride, position_first + position_start, rows_to_pack,
                                              key_value_head_idx * depth, depth, bases,
                                              keys_plane + position_tile_idx * depth_pairs * vector_elements);
            }
        }

        {
            nk_i32_t const value_base = nk_attention_fold_base_sme_(value_exponent);
            for (nk_size_t channel_tile_idx = 0; channel_tile_idx < depth_padded / tile_dimension; channel_tile_idx++) {
                nk_size_t const channel_start = channel_tile_idx * tile_dimension;
                nk_size_t const channels = depth - channel_start < tile_dimension ? depth - channel_start
                                                                                  : tile_dimension;
                nk_size_t const channel_first = key_value_head_idx * depth + channel_start;
                nk_u16_t *tile_output = values_plane + channel_tile_idx * (position_count_padded / 2) * vector_elements;
                for (nk_size_t position_pair_idx = 0; position_pair_idx < position_count_padded / 2;
                     position_pair_idx++) {
                    nk_size_t const position_even = position_pair_idx * 2, position_odd = position_even + 1;
                    svuint16_t even_u16x = svdup_u16(0), odd_u16x = svdup_u16(0);
                    if (position_even < position_count) {
                        nk_size_t const row = position_first + position_even;
                        even_u16x = nk_decode_row_mxfp6e3m2_sme_((nk_u8_t const *)values.elements + row * value_stride,
                                                                 values.scales + row * values.scales_stride,
                                                                 channel_first, channels, value_base);
                    }
                    if (position_odd < position_count) {
                        nk_size_t const row = position_first + position_odd;
                        odd_u16x = nk_decode_row_mxfp6e3m2_sme_((nk_u8_t const *)values.elements + row * value_stride,
                                                                values.scales + row * values.scales_stride,
                                                                channel_first, channels, value_base);
                    }
                    svst1_u16(svptrue_b16(), tile_output + position_pair_idx * vector_elements,
                              svzip1_u16(even_u16x, odd_u16x));
                }
            }
        }
    }
}

/** @c nk_attention_packed_mxfp4_sme_streaming_ for MXFP6 E3M2, over the dots stager. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_mxfp6e3m2_sme_streaming_(                    //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_u16_t), blocks = depth / 32;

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
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                                 row_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t queries_packed[2][(nk_attention_max_depth_sme_k / 2) * 2 * nk_attention_max_tile_sme_k];
    nk_i32_t bases[nk_attention_max_tile_sme_k];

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
            nk_size_t const plane_bytes = position_count_padded * row_bytes;
            nk_u16_t const *keys_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                            key_value_head_idx * plane_bytes);
            nk_u16_t const *values_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                              (key_value_head_count + key_value_head_idx) *
                                                                  plane_bytes);
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity;
                 row_block_start < row_end; row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_count - row_block_start < block_rows_capacity)
                                                 ? row_count - row_block_start
                                                 : block_rows_capacity;
                nk_size_t const block_token = query_first + row_block_start;
                nk_i32_t query_base = 0;
                nk_f32_t const block_scale2 = nk_attention_block_scale2_sme_(
                    queries.scales + block_token * queries.scales_stride + head_idx * blocks, queries.scales_stride,
                    block_rows, blocks, key_exponent, value_exponent, scale2, &query_base);
                if (block_scale2 == 0) continue;
                for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = query_base;
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = block_rows <= tile_row_start ? 0
                                                    : block_rows - tile_row_start < tile_dimension
                                                        ? block_rows - tile_row_start
                                                        : tile_dimension;
                    nk_stage_panel_mxfp6e3m2_sme_(queries, query_stride, block_token + tile_row_start, rows_to_stage,
                                                  head_idx * depth, depth, bases, queries_packed[row_tile_idx]);
                }
                nk_attention_block_bf16_sme_streaming_(
                    queries_packed[0], queries_packed[1], keys_plane, values_plane, depth, position_count,
                    slot_positions, band, first_position + (nk_i64_t)row_block_start, block_rows,
                    row_begin > row_block_start ? row_begin - row_block_start : 0, row_end - row_block_start,
                    block_scale2, 1.0f, value_base, output + block_token * output_stride_floats + head_idx * depth,
                    output_stride_floats,
                    log_sum_exp ? log_sum_exp + block_token * head_count + head_idx : NUMKONG_NULL, head_count);
            }
        }
    }
}

/** One exact MXFP6 E3M2 query row of @p query_codes and @p query_scales against positions
 *  @p key_begin up to @p key_end of @p planes into @p output_row, as
 *  @c nk_attention_packed_mxfp6e3m2_serial_ computes it, and its log-sum-exp into @p log_sum_exp
 *  unless that is null. */
NUMKONG_INLINE void nk_attention_exact_row_mxfp6e3m2_sme_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                          nk_attention_exact_planes_sme_t const *planes,
                                                          nk_size_t key_begin, nk_size_t key_end, nk_f32_t scale2,
                                                          nk_f32_t *output_row, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32;
    nk_align_(64) nk_f32_t elements[nk_attention_max_depth_sme_k];
    nk_align_(64) nk_u8_t row[nk_attention_max_depth_sme_k + nk_attention_max_depth_sme_k / 32];
    nk_f32_t max2 = NUMKONG_F32_MIN;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_scales = planes->key_scales + position * blocks;
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp6e3m2_sme_(
            nk_attention_key_elements_sme_(planes->keys_plane, key_scales, planes->key_fold, planes->tile_dimension,
                                           depth, position, elements),
            key_scales, depth, row);
        nk_f32_t const scaled2 = nk_attention_score_mxfp6e3m2_serial_(query_codes, query_scales, key_row,
                                                                      planes->key_exponent, depth, scale2);
        if (scaled2 > max2) max2 = scaled2;
    }
    for (nk_size_t channel = 0; channel < depth; channel++) output_row[channel] = 0;
    nk_f32_t weights_sum = 0;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_scales = planes->key_scales + position * blocks;
        nk_u8_t const *value_scales = planes->value_scales + position * blocks;
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp6e3m2_sme_(
            nk_attention_key_elements_sme_(planes->keys_plane, key_scales, planes->key_fold, planes->tile_dimension,
                                           depth, position, elements),
            key_scales, depth, row);
        nk_f32_t const weight = nk_f32_exp2_serial_(nk_attention_score_mxfp6e3m2_serial_(query_codes, query_scales,
                                                                                         key_row, planes->key_exponent,
                                                                                         depth, scale2) -
                                                    max2);
        nk_u8_t const *value_row = nk_attention_raw_row_mxfp6e3m2_sme_(
            nk_attention_value_elements_sme_(planes->values_plane, value_scales, planes->value_fold,
                                             planes->tile_dimension, depth, planes->position_pairs, position, elements),
            value_scales, depth, row);
        weights_sum += weight;
        for (nk_size_t channel = 0; channel < depth; channel++)
            output_row[channel] += weight * nk_attention_plane_mxfp6e3m2_serial_(value_row, planes->value_exponent,
                                                                                 depth, channel);
    }
    nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
    for (nk_size_t channel = 0; channel < depth; channel++)
        output_row[channel] = nk_scale_f32_serial_(output_row[channel] * inverse_sum, planes->value_base);
    if (log_sum_exp) *log_sum_exp = nk_attention_log_sum_exp_serial_(max2, weights_sum);
}

/** The exact MXFP6 E3M2 rows @p row_begin up to @p row_end of a segment of @p row_count query rows
 *  from token @p query_first, for head @p head_idx of @p head_count over @p planes: the query
 *  blocks that @c nk_attention_block_scale2_sme_ sends to the exact path, each row through
 *  @c nk_attention_exact_row_mxfp6e3m2_sme_. */
NUMKONG_INLINE void nk_attention_exact_rows_mxfp6e3m2_sme_(
    nk_cross_operand_t queries, nk_size_t query_stride, nk_size_t head_idx, nk_size_t head_count, nk_size_t query_first,
    nk_size_t row_begin, nk_size_t row_end, nk_size_t row_count, nk_diagonal_band_t band, nk_i64_t first_position,
    nk_size_t position_count, nk_attention_exact_planes_sme_t const *planes, nk_f32_t scale2, nk_f32_t *output,
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32, block_rows_capacity = 2 * planes->tile_dimension;
    for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity; row_block_start < row_end;
         row_block_start += block_rows_capacity) {
        nk_size_t const block_rows = row_count - row_block_start < block_rows_capacity ? row_count - row_block_start
                                                                                       : block_rows_capacity;
        nk_i32_t block_base = 0;
        if (nk_attention_block_scale2_sme_(
                queries.scales + (query_first + row_block_start) * queries.scales_stride + head_idx * blocks,
                queries.scales_stride, block_rows, blocks, planes->key_exponent, planes->value_exponent, scale2,
                &block_base) != 0)
            continue;
        nk_size_t const block_end = row_block_start + block_rows < row_end ? row_block_start + block_rows : row_end;
        for (nk_size_t row = row_begin > row_block_start ? row_begin : row_block_start; row < block_end; row++) {
            nk_size_t const token = query_first + row;
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row, position_count, &key_begin, &key_end);
            nk_attention_exact_row_mxfp6e3m2_sme_(
                (nk_u8_t const *)queries.elements + token * query_stride + head_idx * depth,
                queries.scales + token * queries.scales_stride + head_idx * blocks, planes, key_begin, key_end, scale2,
                output + token * output_stride_floats + head_idx * depth,
                log_sum_exp ? log_sum_exp + token * head_count + head_idx : NUMKONG_NULL);
        }
    }
}

/** @c nk_attention_packed_exact_mxfp4_sme_ for MXFP6 E3M2. */
NUMKONG_OUTLINED void nk_attention_packed_exact_mxfp6e3m2_sme_(                                        //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tile_dimension, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, block_rows_capacity,
                                                                             row_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_size_t const scales_offset = (nk_size_t)((nk_byte_t const *)plane_exponents -
                                                (nk_byte_t const *)key_value_packed) +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, block_rows_capacity);
            nk_size_t const plane_bytes = position_count_padded * row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] + key_value_head_idx * plane_bytes;
            char const *values_plane = payload_base + payload_offsets[segment_idx] +
                                       (key_value_head_count + key_value_head_idx) * plane_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
            nk_u8_t const *key_scales = nk_attention_plane_sources_serial_((void *)key_value_packed, scales_offset,
                                                                           key_value_head_count, key_offsets,
                                                                           segment_idx, key_value_head_idx, 0, blocks);
            nk_u8_t const *value_scales = nk_attention_plane_sources_serial_(
                (void *)key_value_packed, scales_offset, key_value_head_count, key_offsets, segment_idx,
                key_value_head_count + key_value_head_idx, 0, blocks);

            nk_attention_exact_planes_sme_t const planes = {(nk_byte_t const *)keys_plane,
                                                            (nk_byte_t const *)values_plane,
                                                            key_scales,
                                                            value_scales,
                                                            nk_attention_fold_base_sme_(key_exponent),
                                                            nk_attention_fold_base_sme_(value_exponent),
                                                            value_base,
                                                            key_exponent,
                                                            value_exponent,
                                                            tile_dimension,
                                                            depth,
                                                            position_count_padded / 2};
            nk_attention_exact_rows_mxfp6e3m2_sme_(
                queries, query_stride, head_idx, head_count, query_first, row_begin, row_end, query_end - query_first,
                band, first_position, position_count, &planes, scale2, output, output_stride_floats, log_sum_exp);
        }
    }
}

/** @c nk_attention_pack_mxfp4_sme_streaming_ for MXFP8 E4M3, over the dots stager and decoder. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_pack_mxfp8e4m3_sme_streaming_(                        //
    nk_cross_operand_t keys, nk_cross_operand_t values, nk_size_t key_value_head_count, nk_size_t depth, //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count,                   //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,         //
    nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2, row_bytes = depth_padded * sizeof(nk_u16_t);
    nk_size_t const blocks = depth / 32, codes_bytes = depth;

    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                           row_bytes, key_offsets, segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_i32_t bases[nk_attention_max_tile_sme_k];
    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, vector_elements,
                row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), vector_elements);
        nk_size_t const plane_bytes = position_count_padded * row_bytes;
        nk_u16_t *keys_plane = (nk_u16_t *)(payload_base + payload_offset + key_value_head_idx * plane_bytes);
        nk_u16_t *values_plane = (nk_u16_t *)(payload_base + payload_offset +
                                              (key_value_head_count + key_value_head_idx) * plane_bytes);
        nk_u8_t const *key_scales = keys.scales + position_first * keys.scales_stride + key_value_head_idx * blocks;
        nk_u8_t const *value_scales = values.scales + position_first * values.scales_stride +
                                      key_value_head_idx * blocks;
        nk_i8_t const key_exponent = nk_attention_plane_exponent_ue8m0_(key_scales, keys.scales_stride, position_count,
                                                                        blocks);
        nk_i8_t const value_exponent = nk_attention_plane_exponent_ue8m0_(value_scales, values.scales_stride,
                                                                          position_count, blocks);
        plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx] = key_exponent;
        plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx] = value_exponent;

        {
            nk_i32_t const key_base = nk_attention_fold_base_sme_(key_exponent);
            for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = key_base;
            // Fully padded tiles still run and store the zeros the score stage expects
            for (nk_size_t position_tile_idx = 0; position_tile_idx < position_count_padded / tile_dimension;
                 position_tile_idx++) {
                nk_size_t const position_start = position_tile_idx * tile_dimension;
                nk_size_t const rows_to_pack = position_start >= position_count ? 0
                                               : position_count - position_start < tile_dimension
                                                   ? position_count - position_start
                                                   : tile_dimension;
                nk_stage_panel_mxfp8e4m3_sme_(keys, key_stride, position_first + position_start, rows_to_pack,
                                              key_value_head_idx * depth, depth, bases,
                                              keys_plane + position_tile_idx * depth_pairs * vector_elements);
            }
        }

        {
            nk_i32_t const value_base = nk_attention_fold_base_sme_(value_exponent);
            for (nk_size_t channel_tile_idx = 0; channel_tile_idx < depth_padded / tile_dimension; channel_tile_idx++) {
                nk_size_t const channel_start = channel_tile_idx * tile_dimension;
                nk_size_t const channels = depth - channel_start < tile_dimension ? depth - channel_start
                                                                                  : tile_dimension;
                nk_size_t const channel_first = key_value_head_idx * depth + channel_start;
                nk_u16_t *tile_output = values_plane + channel_tile_idx * (position_count_padded / 2) * vector_elements;
                for (nk_size_t position_pair_idx = 0; position_pair_idx < position_count_padded / 2;
                     position_pair_idx++) {
                    nk_size_t const position_even = position_pair_idx * 2, position_odd = position_even + 1;
                    svuint16_t even_u16x = svdup_u16(0), odd_u16x = svdup_u16(0);
                    if (position_even < position_count) {
                        nk_size_t const row = position_first + position_even;
                        even_u16x = nk_decode_row_mxfp8e4m3_sme_((nk_u8_t const *)values.elements + row * value_stride,
                                                                 values.scales + row * values.scales_stride,
                                                                 channel_first, channels, value_base);
                    }
                    if (position_odd < position_count) {
                        nk_size_t const row = position_first + position_odd;
                        odd_u16x = nk_decode_row_mxfp8e4m3_sme_((nk_u8_t const *)values.elements + row * value_stride,
                                                                values.scales + row * values.scales_stride,
                                                                channel_first, channels, value_base);
                    }
                    svst1_u16(svptrue_b16(), tile_output + position_pair_idx * vector_elements,
                              svzip1_u16(even_u16x, odd_u16x));
                }
            }
        }
    }
}

/** @c nk_attention_packed_mxfp4_sme_streaming_ for MXFP8 E4M3, over the dots stager. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_mxfp8e4m3_sme_streaming_(                    //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_u16_t), blocks = depth / 32;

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
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                                 row_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t queries_packed[2][(nk_attention_max_depth_sme_k / 2) * 2 * nk_attention_max_tile_sme_k];
    nk_i32_t bases[nk_attention_max_tile_sme_k];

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
            nk_size_t const plane_bytes = position_count_padded * row_bytes;
            nk_u16_t const *keys_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                            key_value_head_idx * plane_bytes);
            nk_u16_t const *values_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                              (key_value_head_count + key_value_head_idx) *
                                                                  plane_bytes);
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity;
                 row_block_start < row_end; row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_count - row_block_start < block_rows_capacity)
                                                 ? row_count - row_block_start
                                                 : block_rows_capacity;
                nk_size_t const block_token = query_first + row_block_start;
                nk_i32_t query_base = 0;
                nk_f32_t const block_scale2 = nk_attention_block_scale2_sme_(
                    queries.scales + block_token * queries.scales_stride + head_idx * blocks, queries.scales_stride,
                    block_rows, blocks, key_exponent, value_exponent, scale2, &query_base);
                if (block_scale2 == 0) continue;
                for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = query_base;
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = block_rows <= tile_row_start ? 0
                                                    : block_rows - tile_row_start < tile_dimension
                                                        ? block_rows - tile_row_start
                                                        : tile_dimension;
                    nk_stage_panel_mxfp8e4m3_sme_(queries, query_stride, block_token + tile_row_start, rows_to_stage,
                                                  head_idx * depth, depth, bases, queries_packed[row_tile_idx]);
                }
                nk_attention_block_bf16_sme_streaming_(
                    queries_packed[0], queries_packed[1], keys_plane, values_plane, depth, position_count,
                    slot_positions, band, first_position + (nk_i64_t)row_block_start, block_rows,
                    row_begin > row_block_start ? row_begin - row_block_start : 0, row_end - row_block_start,
                    block_scale2, 1.0f, value_base, output + block_token * output_stride_floats + head_idx * depth,
                    output_stride_floats,
                    log_sum_exp ? log_sum_exp + block_token * head_count + head_idx : NUMKONG_NULL, head_count);
            }
        }
    }
}

/** One exact MXFP8 E4M3 query row of @p query_codes and @p query_scales against positions
 *  @p key_begin up to @p key_end of @p planes into @p output_row, as
 *  @c nk_attention_packed_mxfp8e4m3_serial_ computes it, and its log-sum-exp into @p log_sum_exp
 *  unless that is null. */
NUMKONG_INLINE void nk_attention_exact_row_mxfp8e4m3_sme_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                          nk_attention_exact_planes_sme_t const *planes,
                                                          nk_size_t key_begin, nk_size_t key_end, nk_f32_t scale2,
                                                          nk_f32_t *output_row, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32;
    nk_align_(64) nk_f32_t elements[nk_attention_max_depth_sme_k];
    nk_align_(64) nk_u8_t row[nk_attention_max_depth_sme_k + nk_attention_max_depth_sme_k / 32];
    nk_f32_t max2 = NUMKONG_F32_MIN;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_scales = planes->key_scales + position * blocks;
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp8e4m3_sme_(
            nk_attention_key_elements_sme_(planes->keys_plane, key_scales, planes->key_fold, planes->tile_dimension,
                                           depth, position, elements),
            key_scales, depth, row);
        nk_f32_t const scaled2 = nk_attention_score_mxfp8e4m3_serial_(query_codes, query_scales, key_row,
                                                                      planes->key_exponent, depth, scale2);
        if (scaled2 > max2) max2 = scaled2;
    }
    for (nk_size_t channel = 0; channel < depth; channel++) output_row[channel] = 0;
    nk_f32_t weights_sum = 0;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_scales = planes->key_scales + position * blocks;
        nk_u8_t const *value_scales = planes->value_scales + position * blocks;
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp8e4m3_sme_(
            nk_attention_key_elements_sme_(planes->keys_plane, key_scales, planes->key_fold, planes->tile_dimension,
                                           depth, position, elements),
            key_scales, depth, row);
        nk_f32_t const weight = nk_f32_exp2_serial_(nk_attention_score_mxfp8e4m3_serial_(query_codes, query_scales,
                                                                                         key_row, planes->key_exponent,
                                                                                         depth, scale2) -
                                                    max2);
        nk_u8_t const *value_row = nk_attention_raw_row_mxfp8e4m3_sme_(
            nk_attention_value_elements_sme_(planes->values_plane, value_scales, planes->value_fold,
                                             planes->tile_dimension, depth, planes->position_pairs, position, elements),
            value_scales, depth, row);
        weights_sum += weight;
        for (nk_size_t channel = 0; channel < depth; channel++)
            output_row[channel] += weight * nk_attention_plane_mxfp8e4m3_serial_(value_row, planes->value_exponent,
                                                                                 depth, channel);
    }
    nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
    for (nk_size_t channel = 0; channel < depth; channel++)
        output_row[channel] = nk_scale_f32_serial_(output_row[channel] * inverse_sum, planes->value_base);
    if (log_sum_exp) *log_sum_exp = nk_attention_log_sum_exp_serial_(max2, weights_sum);
}

/** The exact MXFP8 E4M3 rows @p row_begin up to @p row_end of a segment of @p row_count query rows
 *  from token @p query_first, for head @p head_idx of @p head_count over @p planes: the query
 *  blocks that @c nk_attention_block_scale2_sme_ sends to the exact path, each row through
 *  @c nk_attention_exact_row_mxfp8e4m3_sme_. */
NUMKONG_INLINE void nk_attention_exact_rows_mxfp8e4m3_sme_(
    nk_cross_operand_t queries, nk_size_t query_stride, nk_size_t head_idx, nk_size_t head_count, nk_size_t query_first,
    nk_size_t row_begin, nk_size_t row_end, nk_size_t row_count, nk_diagonal_band_t band, nk_i64_t first_position,
    nk_size_t position_count, nk_attention_exact_planes_sme_t const *planes, nk_f32_t scale2, nk_f32_t *output,
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32, block_rows_capacity = 2 * planes->tile_dimension;
    for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity; row_block_start < row_end;
         row_block_start += block_rows_capacity) {
        nk_size_t const block_rows = row_count - row_block_start < block_rows_capacity ? row_count - row_block_start
                                                                                       : block_rows_capacity;
        nk_i32_t block_base = 0;
        if (nk_attention_block_scale2_sme_(
                queries.scales + (query_first + row_block_start) * queries.scales_stride + head_idx * blocks,
                queries.scales_stride, block_rows, blocks, planes->key_exponent, planes->value_exponent, scale2,
                &block_base) != 0)
            continue;
        nk_size_t const block_end = row_block_start + block_rows < row_end ? row_block_start + block_rows : row_end;
        for (nk_size_t row = row_begin > row_block_start ? row_begin : row_block_start; row < block_end; row++) {
            nk_size_t const token = query_first + row;
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row, position_count, &key_begin, &key_end);
            nk_attention_exact_row_mxfp8e4m3_sme_(
                (nk_u8_t const *)queries.elements + token * query_stride + head_idx * depth,
                queries.scales + token * queries.scales_stride + head_idx * blocks, planes, key_begin, key_end, scale2,
                output + token * output_stride_floats + head_idx * depth,
                log_sum_exp ? log_sum_exp + token * head_count + head_idx : NUMKONG_NULL);
        }
    }
}

/** @c nk_attention_packed_exact_mxfp4_sme_ for MXFP8 E4M3. */
NUMKONG_OUTLINED void nk_attention_packed_exact_mxfp8e4m3_sme_(                                        //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tile_dimension, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, block_rows_capacity,
                                                                             row_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_size_t const scales_offset = (nk_size_t)((nk_byte_t const *)plane_exponents -
                                                (nk_byte_t const *)key_value_packed) +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, block_rows_capacity);
            nk_size_t const plane_bytes = position_count_padded * row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] + key_value_head_idx * plane_bytes;
            char const *values_plane = payload_base + payload_offsets[segment_idx] +
                                       (key_value_head_count + key_value_head_idx) * plane_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
            nk_u8_t const *key_scales = nk_attention_plane_sources_serial_((void *)key_value_packed, scales_offset,
                                                                           key_value_head_count, key_offsets,
                                                                           segment_idx, key_value_head_idx, 0, blocks);
            nk_u8_t const *value_scales = nk_attention_plane_sources_serial_(
                (void *)key_value_packed, scales_offset, key_value_head_count, key_offsets, segment_idx,
                key_value_head_count + key_value_head_idx, 0, blocks);

            nk_attention_exact_planes_sme_t const planes = {(nk_byte_t const *)keys_plane,
                                                            (nk_byte_t const *)values_plane,
                                                            key_scales,
                                                            value_scales,
                                                            nk_attention_fold_base_sme_(key_exponent),
                                                            nk_attention_fold_base_sme_(value_exponent),
                                                            value_base,
                                                            key_exponent,
                                                            value_exponent,
                                                            tile_dimension,
                                                            depth,
                                                            position_count_padded / 2};
            nk_attention_exact_rows_mxfp8e4m3_sme_(
                queries, query_stride, head_idx, head_count, query_first, row_begin, row_end, query_end - query_first,
                band, first_position, position_count, &planes, scale2, output, output_stride_floats, log_sum_exp);
        }
    }
}

/** @c nk_attention_pack_mxfp4_sme_streaming_ for MXFP8 E5M2, over the dots stager and decoder. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_pack_mxfp8e5m2_sme_streaming_(                        //
    nk_cross_operand_t keys, nk_cross_operand_t values, nk_size_t key_value_head_count, nk_size_t depth, //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count,                   //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,         //
    nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_pairs = depth_padded / 2, row_bytes = depth_padded * sizeof(nk_u16_t);
    nk_size_t const blocks = depth / 32, codes_bytes = depth;

    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                           row_bytes, key_offsets, segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    nk_size_t const plane_exponents_size = nk_attention_plane_exponents_size_serial_(key_value_head_count,
                                                                                     segment_count);
    if (tasks_begin == 0)
        for (nk_size_t entry = 2 * total_tasks; entry < plane_exponents_size; entry++) plane_exponents[entry] = 0;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_i32_t bases[nk_attention_max_tile_sme_k];
    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, vector_elements,
                row_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), vector_elements);
        nk_size_t const plane_bytes = position_count_padded * row_bytes;
        nk_u16_t *keys_plane = (nk_u16_t *)(payload_base + payload_offset + key_value_head_idx * plane_bytes);
        nk_u16_t *values_plane = (nk_u16_t *)(payload_base + payload_offset +
                                              (key_value_head_count + key_value_head_idx) * plane_bytes);
        nk_u8_t const *key_scales = keys.scales + position_first * keys.scales_stride + key_value_head_idx * blocks;
        nk_u8_t const *value_scales = values.scales + position_first * values.scales_stride +
                                      key_value_head_idx * blocks;
        nk_i8_t const key_exponent = nk_attention_plane_exponent_ue8m0_(key_scales, keys.scales_stride, position_count,
                                                                        blocks);
        nk_i8_t const value_exponent = nk_attention_plane_exponent_ue8m0_(value_scales, values.scales_stride,
                                                                          position_count, blocks);
        plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx] = key_exponent;
        plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx] = value_exponent;

        {
            nk_i32_t const key_base = nk_attention_fold_base_sme_(key_exponent);
            for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = key_base;
            // Fully padded tiles still run and store the zeros the score stage expects
            for (nk_size_t position_tile_idx = 0; position_tile_idx < position_count_padded / tile_dimension;
                 position_tile_idx++) {
                nk_size_t const position_start = position_tile_idx * tile_dimension;
                nk_size_t const rows_to_pack = position_start >= position_count ? 0
                                               : position_count - position_start < tile_dimension
                                                   ? position_count - position_start
                                                   : tile_dimension;
                nk_stage_panel_mxfp8e5m2_sme_(keys, key_stride, position_first + position_start, rows_to_pack,
                                              key_value_head_idx * depth, depth, bases,
                                              keys_plane + position_tile_idx * depth_pairs * vector_elements);
            }
        }

        {
            nk_i32_t const value_base = nk_attention_fold_base_sme_(value_exponent);
            for (nk_size_t channel_tile_idx = 0; channel_tile_idx < depth_padded / tile_dimension; channel_tile_idx++) {
                nk_size_t const channel_start = channel_tile_idx * tile_dimension;
                nk_size_t const channels = depth - channel_start < tile_dimension ? depth - channel_start
                                                                                  : tile_dimension;
                nk_size_t const channel_first = key_value_head_idx * depth + channel_start;
                nk_u16_t *tile_output = values_plane + channel_tile_idx * (position_count_padded / 2) * vector_elements;
                for (nk_size_t position_pair_idx = 0; position_pair_idx < position_count_padded / 2;
                     position_pair_idx++) {
                    nk_size_t const position_even = position_pair_idx * 2, position_odd = position_even + 1;
                    svuint16_t even_u16x = svdup_u16(0), odd_u16x = svdup_u16(0);
                    if (position_even < position_count) {
                        nk_size_t const row = position_first + position_even;
                        even_u16x = nk_decode_row_mxfp8e5m2_sme_((nk_u8_t const *)values.elements + row * value_stride,
                                                                 values.scales + row * values.scales_stride,
                                                                 channel_first, channels, value_base);
                    }
                    if (position_odd < position_count) {
                        nk_size_t const row = position_first + position_odd;
                        odd_u16x = nk_decode_row_mxfp8e5m2_sme_((nk_u8_t const *)values.elements + row * value_stride,
                                                                values.scales + row * values.scales_stride,
                                                                channel_first, channels, value_base);
                    }
                    svst1_u16(svptrue_b16(), tile_output + position_pair_idx * vector_elements,
                              svzip1_u16(even_u16x, odd_u16x));
                }
            }
        }
    }
}

/** @c nk_attention_packed_mxfp4_sme_streaming_ for MXFP8 E5M2, over the dots stager. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_mxfp8e5m2_sme_streaming_(                    //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_elements = svcnth();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_u16_t), blocks = depth / 32;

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
                                     nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                                 row_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_u16_t queries_packed[2][(nk_attention_max_depth_sme_k / 2) * 2 * nk_attention_max_tile_sme_k];
    nk_i32_t bases[nk_attention_max_tile_sme_k];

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
            nk_size_t const plane_bytes = position_count_padded * row_bytes;
            nk_u16_t const *keys_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                            key_value_head_idx * plane_bytes);
            nk_u16_t const *values_plane = (nk_u16_t const *)(payload_base + payload_offsets[segment_idx] +
                                                              (key_value_head_count + key_value_head_idx) *
                                                                  plane_bytes);
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);

            nk_size_t const row_count = query_end - query_first;
            for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity;
                 row_block_start < row_end; row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_count - row_block_start < block_rows_capacity)
                                                 ? row_count - row_block_start
                                                 : block_rows_capacity;
                nk_size_t const block_token = query_first + row_block_start;
                nk_i32_t query_base = 0;
                nk_f32_t const block_scale2 = nk_attention_block_scale2_sme_(
                    queries.scales + block_token * queries.scales_stride + head_idx * blocks, queries.scales_stride,
                    block_rows, blocks, key_exponent, value_exponent, scale2, &query_base);
                if (block_scale2 == 0) continue;
                for (nk_size_t lane_idx = 0; lane_idx < tile_dimension; lane_idx++) bases[lane_idx] = query_base;
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = block_rows <= tile_row_start ? 0
                                                    : block_rows - tile_row_start < tile_dimension
                                                        ? block_rows - tile_row_start
                                                        : tile_dimension;
                    nk_stage_panel_mxfp8e5m2_sme_(queries, query_stride, block_token + tile_row_start, rows_to_stage,
                                                  head_idx * depth, depth, bases, queries_packed[row_tile_idx]);
                }
                nk_attention_block_bf16_sme_streaming_(
                    queries_packed[0], queries_packed[1], keys_plane, values_plane, depth, position_count,
                    slot_positions, band, first_position + (nk_i64_t)row_block_start, block_rows,
                    row_begin > row_block_start ? row_begin - row_block_start : 0, row_end - row_block_start,
                    block_scale2, 1.0f, value_base, output + block_token * output_stride_floats + head_idx * depth,
                    output_stride_floats,
                    log_sum_exp ? log_sum_exp + block_token * head_count + head_idx : NUMKONG_NULL, head_count);
            }
        }
    }
}

/** One exact MXFP8 E5M2 query row of @p query_codes and @p query_scales against positions
 *  @p key_begin up to @p key_end of @p planes into @p output_row, as
 *  @c nk_attention_packed_mxfp8e5m2_serial_ computes it, and its log-sum-exp into @p log_sum_exp
 *  unless that is null. */
NUMKONG_INLINE void nk_attention_exact_row_mxfp8e5m2_sme_(nk_u8_t const *query_codes, nk_u8_t const *query_scales,
                                                          nk_attention_exact_planes_sme_t const *planes,
                                                          nk_size_t key_begin, nk_size_t key_end, nk_f32_t scale2,
                                                          nk_f32_t *output_row, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32;
    nk_align_(64) nk_f32_t elements[nk_attention_max_depth_sme_k];
    nk_align_(64) nk_u8_t row[nk_attention_max_depth_sme_k + nk_attention_max_depth_sme_k / 32];
    nk_f32_t max2 = NUMKONG_F32_MIN;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_scales = planes->key_scales + position * blocks;
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp8e5m2_sme_(
            nk_attention_key_elements_sme_(planes->keys_plane, key_scales, planes->key_fold, planes->tile_dimension,
                                           depth, position, elements),
            key_scales, depth, row);
        nk_f32_t const scaled2 = nk_attention_score_mxfp8e5m2_serial_(query_codes, query_scales, key_row,
                                                                      planes->key_exponent, depth, scale2);
        if (scaled2 > max2) max2 = scaled2;
    }
    for (nk_size_t channel = 0; channel < depth; channel++) output_row[channel] = 0;
    nk_f32_t weights_sum = 0;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_scales = planes->key_scales + position * blocks;
        nk_u8_t const *value_scales = planes->value_scales + position * blocks;
        nk_u8_t const *key_row = nk_attention_raw_row_mxfp8e5m2_sme_(
            nk_attention_key_elements_sme_(planes->keys_plane, key_scales, planes->key_fold, planes->tile_dimension,
                                           depth, position, elements),
            key_scales, depth, row);
        nk_f32_t const weight = nk_f32_exp2_serial_(nk_attention_score_mxfp8e5m2_serial_(query_codes, query_scales,
                                                                                         key_row, planes->key_exponent,
                                                                                         depth, scale2) -
                                                    max2);
        nk_u8_t const *value_row = nk_attention_raw_row_mxfp8e5m2_sme_(
            nk_attention_value_elements_sme_(planes->values_plane, value_scales, planes->value_fold,
                                             planes->tile_dimension, depth, planes->position_pairs, position, elements),
            value_scales, depth, row);
        weights_sum += weight;
        for (nk_size_t channel = 0; channel < depth; channel++)
            output_row[channel] += weight * nk_attention_plane_mxfp8e5m2_serial_(value_row, planes->value_exponent,
                                                                                 depth, channel);
    }
    nk_f32_t const inverse_sum = weights_sum > 0 ? 1 / weights_sum : 0;
    for (nk_size_t channel = 0; channel < depth; channel++)
        output_row[channel] = nk_scale_f32_serial_(output_row[channel] * inverse_sum, planes->value_base);
    if (log_sum_exp) *log_sum_exp = nk_attention_log_sum_exp_serial_(max2, weights_sum);
}

/** The exact MXFP8 E5M2 rows @p row_begin up to @p row_end of a segment of @p row_count query rows
 *  from token @p query_first, for head @p head_idx of @p head_count over @p planes: the query
 *  blocks that @c nk_attention_block_scale2_sme_ sends to the exact path, each row through
 *  @c nk_attention_exact_row_mxfp8e5m2_sme_. */
NUMKONG_INLINE void nk_attention_exact_rows_mxfp8e5m2_sme_(
    nk_cross_operand_t queries, nk_size_t query_stride, nk_size_t head_idx, nk_size_t head_count, nk_size_t query_first,
    nk_size_t row_begin, nk_size_t row_end, nk_size_t row_count, nk_diagonal_band_t band, nk_i64_t first_position,
    nk_size_t position_count, nk_attention_exact_planes_sme_t const *planes, nk_f32_t scale2, nk_f32_t *output,
    nk_size_t output_stride_floats, nk_f32_t *log_sum_exp) {
    nk_size_t const depth = planes->depth, blocks = depth / 32, block_rows_capacity = 2 * planes->tile_dimension;
    for (nk_size_t row_block_start = row_begin / block_rows_capacity * block_rows_capacity; row_block_start < row_end;
         row_block_start += block_rows_capacity) {
        nk_size_t const block_rows = row_count - row_block_start < block_rows_capacity ? row_count - row_block_start
                                                                                       : block_rows_capacity;
        nk_i32_t block_base = 0;
        if (nk_attention_block_scale2_sme_(
                queries.scales + (query_first + row_block_start) * queries.scales_stride + head_idx * blocks,
                queries.scales_stride, block_rows, blocks, planes->key_exponent, planes->value_exponent, scale2,
                &block_base) != 0)
            continue;
        nk_size_t const block_end = row_block_start + block_rows < row_end ? row_block_start + block_rows : row_end;
        for (nk_size_t row = row_begin > row_block_start ? row_begin : row_block_start; row < block_end; row++) {
            nk_size_t const token = query_first + row;
            nk_size_t key_begin, key_end;
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row, position_count, &key_begin, &key_end);
            nk_attention_exact_row_mxfp8e5m2_sme_(
                (nk_u8_t const *)queries.elements + token * query_stride + head_idx * depth,
                queries.scales + token * queries.scales_stride + head_idx * blocks, planes, key_begin, key_end, scale2,
                output + token * output_stride_floats + head_idx * depth,
                log_sum_exp ? log_sum_exp + token * head_count + head_idx : NUMKONG_NULL);
        }
    }
}

/** @c nk_attention_packed_exact_mxfp4_sme_ for MXFP8 E5M2. */
NUMKONG_OUTLINED void nk_attention_packed_exact_mxfp8e5m2_sme_(                                        //
    nk_cross_operand_t queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                             //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2,   //
    nk_diagonal_band_t band, nk_size_t tile_dimension, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const row_bytes = depth * sizeof(nk_bf16_t), blocks = depth / 32;
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *payload_base = (char const *)key_value_packed + sizeof(*header) +
                               nk_attention_pack_directory_size_(segment_count);
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, block_rows_capacity,
                                                                             row_bytes, key_offsets, segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_size_t const scales_offset = (nk_size_t)((nk_byte_t const *)plane_exponents -
                                                (nk_byte_t const *)key_value_packed) +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, block_rows_capacity);
            nk_size_t const plane_bytes = position_count_padded * row_bytes;
            char const *keys_plane = payload_base + payload_offsets[segment_idx] + key_value_head_idx * plane_bytes;
            char const *values_plane = payload_base + payload_offsets[segment_idx] +
                                       (key_value_head_count + key_value_head_idx) * plane_bytes;
            nk_i8_t const key_exponent = plane_exponents[2 * segment_idx * key_value_head_count + key_value_head_idx];
            nk_i8_t const value_exponent =
                plane_exponents[(2 * segment_idx + 1) * key_value_head_count + key_value_head_idx];
            nk_i32_t const value_base = nk_attention_plane_base_serial_(value_exponent);
            nk_u8_t const *key_scales = nk_attention_plane_sources_serial_((void *)key_value_packed, scales_offset,
                                                                           key_value_head_count, key_offsets,
                                                                           segment_idx, key_value_head_idx, 0, blocks);
            nk_u8_t const *value_scales = nk_attention_plane_sources_serial_(
                (void *)key_value_packed, scales_offset, key_value_head_count, key_offsets, segment_idx,
                key_value_head_count + key_value_head_idx, 0, blocks);

            nk_attention_exact_planes_sme_t const planes = {(nk_byte_t const *)keys_plane,
                                                            (nk_byte_t const *)values_plane,
                                                            key_scales,
                                                            value_scales,
                                                            nk_attention_fold_base_sme_(key_exponent),
                                                            nk_attention_fold_base_sme_(value_exponent),
                                                            value_base,
                                                            key_exponent,
                                                            value_exponent,
                                                            tile_dimension,
                                                            depth,
                                                            position_count_padded / 2};
            nk_attention_exact_rows_mxfp8e5m2_sme_(
                queries, query_stride, head_idx, head_count, query_first, row_begin, row_end, query_end - query_first,
                band, first_position, position_count, &planes, scale2, output, output_stride_floats, log_sum_exp);
        }
    }
}

/** Bytes of a pack of raw I8 planes, positions padded like the 16-bit ones. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_b8_sme_(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, nk_cntw_sme_());
    return nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, nk_cnth_sme_(), depth_padded);
}

/**
 *  @brief Streaming pack core for I8 K/V planes.
 *
 *  K becomes quad-interleaved SMOPA operand vectors <tt>[position_tile][depth_quad]</tt> through the ZA0
 *  horizontal-write / vertical-read transpose; V becomes transposed quad-interleaved vectors
 *  <tt>[channel_tile][position_quad]</tt> through a two-level @c ZIP1, so P × V runs as USMOPA outer
 *  products over positions with the U8 probabilities.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_pack_i8_sme_streaming_(      //
    nk_i8_t const *keys, nk_i8_t const *values, nk_size_t key_value_head_count, //
    nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,  //
    nk_size_t segment_count, nk_size_t key_stride, nk_size_t value_stride,      //
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_bytes = svcntb();
    nk_size_t const position_multiple = svcnth();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_quads = depth_padded / 4;

    char *payload_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                         nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    svbool_t const predicate_all_b32x = svptrue_b32();

    nk_size_t payload_segment = 0;
    nk_u64_t payload_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; payload_segment < segment_idx; payload_segment++)
            payload_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, position_multiple,
                depth_padded);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), position_multiple);
        nk_size_t const plane_bytes = position_count_padded * depth_padded;
        nk_u8_t *keys_plane = (nk_u8_t *)(payload_base + payload_offset + key_value_head_idx * plane_bytes);
        nk_u8_t *values_plane = (nk_u8_t *)(payload_base + payload_offset +
                                            (key_value_head_count + key_value_head_idx) * plane_bytes);

        // K: quad-interleave each position tile via the ZA0 transpose; fully padded tiles
        // still run and store the zeros the score stage expects.
        for (nk_size_t position_tile_idx = 0; position_tile_idx < position_count_padded / tile_dimension;
             position_tile_idx++) {
            nk_size_t const position_start = position_tile_idx * tile_dimension;
            nk_size_t const rows_to_pack = (position_start + tile_dimension <= position_count) ? tile_dimension
                                           : (position_start < position_count) ? position_count - position_start
                                                                               : 0;
            char const *source = (char const *)keys + (position_first + position_start) * key_stride +
                                 key_value_head_idx * depth;
            svbool_t const row_predicate_b32x = svwhilelt_b32_u64(0u, rows_to_pack);
            nk_u8_t *tile_output = keys_plane + position_tile_idx * depth_quads * vector_bytes;
            for (nk_size_t step = 0; step < depth_quads; step++) {
                nk_size_t const slice = step % tile_dimension;
                if (slice == 0)
                    for (nk_size_t row_in_tile = 0; row_in_tile < rows_to_pack; row_in_tile++)
                        svwrite_hor_za32_u32_m(0, (uint32_t)row_in_tile, predicate_all_b32x,
                                               svreinterpret_u32_u8(svld1_u8(
                                                   svwhilelt_b8_u64(4 * step, depth),
                                                   (nk_u8_t const *)(source + row_in_tile * key_stride) + 4 * step)));
                svuint8_t const packed_u8x = svreinterpret_u8_u32(
                    svread_ver_za32_u32_m(svdup_u32(0), row_predicate_b32x, 0, (uint32_t)slice));
                svst1_u8(svptrue_b8(), tile_output + step * vector_bytes, packed_u8x);
            }
        }

        // V: two-level ZIP1 turns four position rows of a channel tile into the quad-interleaved
        // operand; dead positions and channels arrive as zeros from the predicates.
        for (nk_size_t channel_tile_idx = 0; channel_tile_idx < depth_padded / tile_dimension; channel_tile_idx++) {
            nk_size_t const channel_start = channel_tile_idx * tile_dimension;
            char const *source = (char const *)values + position_first * value_stride + key_value_head_idx * depth +
                                 channel_start;
            nk_u8_t *tile_output = values_plane + channel_tile_idx * (position_count_padded / 4) * vector_bytes;
            svbool_t const channel_predicate_b8x = svwhilelt_b8_u64(channel_start, depth);
            for (nk_size_t position_quad_idx = 0; position_quad_idx < position_count_padded / 4; position_quad_idx++) {
                nk_size_t const position_base = position_quad_idx * 4;
                nk_u8_t const *row = (nk_u8_t const *)(source + position_base * value_stride);
                svbool_t const first_b8x = position_base < position_count ? channel_predicate_b8x : svpfalse_b();
                svbool_t const second_b8x = position_base + 1 < position_count ? channel_predicate_b8x : svpfalse_b();
                svbool_t const third_b8x = position_base + 2 < position_count ? channel_predicate_b8x : svpfalse_b();
                svbool_t const fourth_b8x = position_base + 3 < position_count ? channel_predicate_b8x : svpfalse_b();
                svuint8_t const packed_u8x = nk_interleave_quads_u8x_sme_(
                    svld1_u8(first_b8x, row), svld1_u8(second_b8x, row + value_stride),
                    svld1_u8(third_b8x, row + 2 * value_stride), svld1_u8(fourth_b8x, row + 3 * value_stride));
                svst1_u8(svptrue_b8(), tile_output + position_quad_idx * vector_bytes, packed_u8x);
            }
        }
    }
}

/**
 *  @brief Streaming attention core for I8: exact I32 scores through SMOPA, U8-quantized
 *      probabilities, and USMOPA for the probability × value product.
 *
 *  Mirrors the B16 core's structure — ZA0 quad-interleaving Q staging, 2×2 score blocking
 *  with position-major F32 drains, lane-parallel softmax, channel-major F32 accumulator —
 *  with two I8 twists: weights quantize to trunc(2^(s₂ − m₂) · 255 + 0.5) and assemble into
 *  quad-interleaved U8 operands with three shift-ors per vector, and the P × V drain converts
 *  the exact I32 outer products to F32 before the correction FMA.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_packed_i8_sme_streaming_(                        //
    nk_i8_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp,  //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                          //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) NUMKONG_STREAMING_ {

    nk_size_t const tile_dimension = svcntw();
    nk_size_t const vector_bytes = svcntb();
    nk_size_t const block_rows_capacity = 2 * tile_dimension;
    nk_size_t const panel_width = nk_attention_panel_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const depth_quads = depth_padded / 4;
    nk_size_t const channel_tiles = depth_padded / tile_dimension;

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
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // fold log2e: softmax(x) = softmax₂(x · log₂e)
    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_i32_t const scale_fixed = (nk_i32_t)(scale2 * 32768.0f + 0.5f); // Q15 scale for the integer exponential
    nk_i32_t const delta_floor = // the score delta below which every weight quantizes to zero (2^t · 255 + 0.5 < 1)
        scale_fixed > 0 ? -(nk_i32_t)((10u << 15) / (nk_u32_t)scale_fixed) - 1 : 0;

    nk_align_(64) nk_u8_t queries_packed[2][(nk_attention_max_depth_sme_k / 4) * 4 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_i32_t scores_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u8_t weights_panel[nk_attention_panel_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_f32_t o_acc[nk_attention_max_depth_sme_k * 2 * nk_attention_max_tile_sme_k];
    nk_align_(64) nk_u32_t key_begins[2 * nk_attention_max_tile_sme_k]; // visible key range per query lane
    nk_align_(64) nk_u32_t key_ends[2 * nk_attention_max_tile_sme_k];

    svbool_t const predicate_all_b32x = svptrue_b32();
    svbool_t const predicate_all_b8x = svptrue_b8();
    svfloat32_t const scale2_f32x = svdup_f32(scale2);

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
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(slot_positions, 2 * tile_dimension);
            nk_size_t const position_quads_total = position_count_padded / 4;
            nk_size_t const plane_bytes = position_count_padded * depth_padded;
            nk_size_t const key_value_head_idx = head_idx / head_group_size;
            nk_u8_t const *keys_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx] +
                                                          key_value_head_idx * plane_bytes);
            nk_u8_t const *values_plane = (nk_u8_t const *)(payload_base + payload_offsets[segment_idx] +
                                                            (key_value_head_count + key_value_head_idx) * plane_bytes);

            for (nk_size_t row_block_start = row_begin; row_block_start < row_end;
                 row_block_start += block_rows_capacity) {
                nk_size_t const block_rows = (row_end - row_block_start < block_rows_capacity)
                                                 ? row_end - row_block_start
                                                 : block_rows_capacity;

                // Stage 1: quad-interleave the block's Q rows through the ZA0 transpose, per block.
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    nk_size_t const rows_to_stage = (block_rows > tile_row_start)
                                                        ? ((block_rows - tile_row_start < tile_dimension)
                                                               ? block_rows - tile_row_start
                                                               : tile_dimension)
                                                        : 0;
                    for (nk_size_t depth_batch_start = 0; depth_batch_start < depth_quads;
                         depth_batch_start += tile_dimension) {
                        svbool_t const batch_predicate_b32x = svwhilelt_b32_u64(depth_batch_start, depth_quads);
                        nk_size_t const batch_size = svcntp_b32(svptrue_b32(), batch_predicate_b32x);
                        svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                        for (nk_size_t row_in_tile = 0; row_in_tile < rows_to_stage; row_in_tile++) {
                            char const *row_ptr = (char const *)queries +
                                                  (query_first + row_block_start + tile_row_start + row_in_tile) *
                                                      query_stride +
                                                  head_idx * depth + depth_batch_start * 4;
                            svbool_t const depth_predicate_b8x = svwhilelt_b8_u64(depth_batch_start * 4, depth);
                            svint8_t row_i8x = svld1_s8(depth_predicate_b8x, (int8_t const *)row_ptr);
                            svwrite_hor_za32_s32_m(0, (uint32_t)row_in_tile, batch_predicate_b32x,
                                                   svreinterpret_s32_s8(row_i8x));
                        }
                        for (nk_size_t depth_step = 0; depth_step < batch_size; depth_step++) {
                            svint32_t column_i32x = svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x, 0,
                                                                          (uint32_t)depth_step);
                            svst1_s32(predicate_all_b32x,
                                      (int32_t *)(queries_packed[row_tile_idx] +
                                                  (depth_batch_start + depth_step) * vector_bytes),
                                      column_i32x);
                        }
                    }
                }

                // Per-lane visible key ranges; lanes past the block see no keys.
                // Ranges grow monotonically with the row, so the first and last rows bound it.
                nk_i64_t const block_first_position = first_position + (nk_i64_t)row_block_start;
                for (nk_size_t lane_idx = 0; lane_idx < block_rows_capacity; lane_idx++) {
                    nk_size_t key_begin = 0, key_end = 0;
                    if (lane_idx < block_rows)
                        nk_diagonal_band_row_range_(band, block_first_position + (nk_i64_t)lane_idx, position_count,
                                                    &key_begin, &key_end);
                    key_begins[lane_idx] = (nk_u32_t)key_begin, key_ends[lane_idx] = (nk_u32_t)key_end;
                }
                nk_size_t const block_key_begin = key_begins[0], block_key_end = key_ends[block_rows - 1];
                svuint32_t const key_begins_low_u32x = svld1_u32(predicate_all_b32x, key_begins);
                svuint32_t const key_begins_high_u32x = svld1_u32(predicate_all_b32x, key_begins + tile_dimension);
                svuint32_t const key_ends_low_u32x = svld1_u32(predicate_all_b32x, key_ends);
                svuint32_t const key_ends_high_u32x = svld1_u32(predicate_all_b32x, key_ends + tile_dimension);

                svint32_t running_max_low_i32x = svdup_s32(-2147483647 - 1); // raw scores, one query per lane
                svint32_t running_max_high_i32x = svdup_s32(-2147483647 - 1);
                svfloat32_t running_sum_low_f32x = svdup_f32(0.0f);
                svfloat32_t running_sum_high_f32x = svdup_f32(0.0f);
                for (nk_size_t element_idx = 0; element_idx < depth_padded * block_rows_capacity;
                     element_idx += tile_dimension)
                    svst1_f32(predicate_all_b32x, (float32_t *)(o_acc + element_idx), svdup_f32(0.0f));

                // Only panels crossing some row's range boundary pay for per-lane predicates.
                for (nk_size_t panel_start = block_key_begin / panel_width * panel_width; panel_start < block_key_end;
                     panel_start += panel_width) {
                    nk_size_t const panel_length = (block_key_end - panel_start < panel_width)
                                                       ? block_key_end - panel_start
                                                       : panel_width;
                    nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_(
                        band, block_first_position, block_rows, panel_start, panel_length);
                    if (coverage == nk_diagonal_band_outside_k) continue;
                    int const panel_masked = coverage == nk_diagonal_band_crossing_k;
                    nk_size_t const panel_quads = nk_size_divide_round_up_(panel_length, 4);

                    svint32_t panel_max_low_i32x = svdup_s32(-2147483647 - 1);
                    svint32_t panel_max_high_i32x = svdup_s32(-2147483647 - 1);
                    // Stage 2: 2×2 SMOPA scores over depth quads, exact in I32, drained
                    // position-major as F32 with one query per lane.
                    for (nk_size_t chunk_start = 0; chunk_start < panel_length; chunk_start += block_rows_capacity) {
                        nk_size_t const position_tile_first = (panel_start + chunk_start) / tile_dimension;
                        nk_u8_t const *keys_tile0 = keys_plane + position_tile_first * depth_quads * vector_bytes;
                        nk_u8_t const *keys_tile1 = keys_tile0 + depth_quads * vector_bytes;
                        svzero_za();
                        for (nk_size_t depth_quad_idx = 0; depth_quad_idx < depth_quads; depth_quad_idx++) {
                            svint8_t const queries_low_i8x = svreinterpret_s8_u8(
                                svld1_u8(predicate_all_b8x, queries_packed[0] + depth_quad_idx * vector_bytes));
                            svint8_t const queries_high_i8x = svreinterpret_s8_u8(
                                svld1_u8(predicate_all_b8x, queries_packed[1] + depth_quad_idx * vector_bytes));
                            svint8_t const keys_low_i8x = svreinterpret_s8_u8(
                                svld1_u8(predicate_all_b8x, keys_tile0 + depth_quad_idx * vector_bytes));
                            svint8_t const keys_high_i8x = svreinterpret_s8_u8(
                                svld1_u8(predicate_all_b8x, keys_tile1 + depth_quad_idx * vector_bytes));
                            svmopa_za32_s8_m(0, predicate_all_b8x, predicate_all_b8x, queries_low_i8x, keys_low_i8x);
                            svmopa_za32_s8_m(1, predicate_all_b8x, predicate_all_b8x, queries_low_i8x, keys_high_i8x);
                            svmopa_za32_s8_m(2, predicate_all_b8x, predicate_all_b8x, queries_high_i8x, keys_low_i8x);
                            svmopa_za32_s8_m(3, predicate_all_b8x, predicate_all_b8x, queries_high_i8x, keys_high_i8x);
                        }
                        nk_i32_t *chunk_scores = scores_panel + chunk_start * block_rows_capacity;
                        for (nk_size_t slice_idx = 0; slice_idx < tile_dimension; slice_idx++) {
                            svint32_t const column0_low_i32x = svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x,
                                                                                     0, (uint32_t)slice_idx);
                            svint32_t const column0_high_i32x = svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x,
                                                                                      2, (uint32_t)slice_idx);
                            svint32_t const column1_low_i32x = svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x,
                                                                                     1, (uint32_t)slice_idx);
                            svint32_t const column1_high_i32x = svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x,
                                                                                      3, (uint32_t)slice_idx);
                            // Only valid positions may raise the maximum: a padded zero score above
                            // every real one would quantize all U8 weights to zero and break the
                            // weight-sum-never-zero invariant.
                            svint32_t maximum0_low_i32x = column0_low_i32x, maximum0_high_i32x = column0_high_i32x;
                            svint32_t maximum1_low_i32x = column1_low_i32x, maximum1_high_i32x = column1_high_i32x;
                            if (panel_masked) { // hidden keys never raise the maximum
                                nk_size_t const position0 = panel_start + chunk_start + slice_idx;
                                nk_size_t const position1 = position0 + tile_dimension;
                                svint32_t const hidden_i32x = svdup_s32(-2147483647 - 1);
                                maximum0_low_i32x = svsel_s32(
                                    nk_attention_visible_sme_(key_begins_low_u32x, key_ends_low_u32x, position0),
                                    column0_low_i32x, hidden_i32x);
                                maximum0_high_i32x = svsel_s32(
                                    nk_attention_visible_sme_(key_begins_high_u32x, key_ends_high_u32x, position0),
                                    column0_high_i32x, hidden_i32x);
                                maximum1_low_i32x = svsel_s32(
                                    nk_attention_visible_sme_(key_begins_low_u32x, key_ends_low_u32x, position1),
                                    column1_low_i32x, hidden_i32x);
                                maximum1_high_i32x = svsel_s32(
                                    nk_attention_visible_sme_(key_begins_high_u32x, key_ends_high_u32x, position1),
                                    column1_high_i32x, hidden_i32x);
                            }
                            if (chunk_start + slice_idx < panel_length) {
                                panel_max_low_i32x = svmax_s32_x(predicate_all_b32x, panel_max_low_i32x,
                                                                 maximum0_low_i32x);
                                panel_max_high_i32x = svmax_s32_x(predicate_all_b32x, panel_max_high_i32x,
                                                                  maximum0_high_i32x);
                            }
                            if (chunk_start + tile_dimension + slice_idx < panel_length) {
                                panel_max_low_i32x = svmax_s32_x(predicate_all_b32x, panel_max_low_i32x,
                                                                 maximum1_low_i32x);
                                panel_max_high_i32x = svmax_s32_x(predicate_all_b32x, panel_max_high_i32x,
                                                                  maximum1_high_i32x);
                            }
                            svst1_s32(predicate_all_b32x, (int32_t *)(chunk_scores + slice_idx * block_rows_capacity),
                                      column0_low_i32x);
                            svst1_s32(predicate_all_b32x,
                                      (int32_t *)(chunk_scores + slice_idx * block_rows_capacity + tile_dimension),
                                      column0_high_i32x);
                            svst1_s32(predicate_all_b32x,
                                      (int32_t *)(chunk_scores + (tile_dimension + slice_idx) * block_rows_capacity),
                                      column1_low_i32x);
                            svst1_s32(predicate_all_b32x,
                                      (int32_t *)(chunk_scores + (tile_dimension + slice_idx) * block_rows_capacity +
                                                  tile_dimension),
                                      column1_high_i32x);
                        }
                    }

                    // Stage 3: lane-parallel integer softmax; scores, maxima, and the exponential
                    // all stay in integer arithmetic, and the maximum position lands on exactly
                    // 255, so the weight sum can never be zero.
                    svint32_t const new_max_low_i32x = svmax_s32_x(predicate_all_b32x, running_max_low_i32x,
                                                                   panel_max_low_i32x);
                    svint32_t const new_max_high_i32x = svmax_s32_x(predicate_all_b32x, running_max_high_i32x,
                                                                    panel_max_high_i32x);
                    svfloat32_t const correction_low_f32x = nk_exp2_f32x_sme_(svmul_f32_x( // exact I32 → F32

                        predicate_all_b32x,
                        svsub_f32_x(predicate_all_b32x, svcvt_f32_s32_x(predicate_all_b32x, running_max_low_i32x),
                                    svcvt_f32_s32_x(predicate_all_b32x, new_max_low_i32x)),
                        scale2_f32x));
                    svfloat32_t const correction_high_f32x = nk_exp2_f32x_sme_(svmul_f32_x(
                        predicate_all_b32x,
                        svsub_f32_x(predicate_all_b32x, svcvt_f32_s32_x(predicate_all_b32x, running_max_high_i32x),
                                    svcvt_f32_s32_x(predicate_all_b32x, new_max_high_i32x)),
                        scale2_f32x));
                    running_max_low_i32x = new_max_low_i32x;
                    running_max_high_i32x = new_max_high_i32x;

                    svuint32_t panel_sum_low_u32x = svdup_u32(0); // weights are u8 over <= 512 positions
                    svuint32_t panel_sum_high_u32x = svdup_u32(0);
                    for (nk_size_t quad_idx = 0; quad_idx < panel_quads; quad_idx++) {
                        svuint32_t quantized_low_u32x = svdup_u32(0), quantized_high_u32x = svdup_u32(0);
                        nk_size_t const quad_length = // padded slots keep their zero bytes: weight zero
                            panel_length - quad_idx * 4 < 4 ? panel_length - quad_idx * 4 : 4;
                        for (nk_size_t position_in_quad = 0; position_in_quad < quad_length; position_in_quad++) {
                            nk_size_t const position_idx = quad_idx * 4 + position_in_quad;
                            nk_i32_t const *position_scores = scores_panel + position_idx * block_rows_capacity;
                            svint32_t const delta_low_i32x = svmax_n_s32_x(
                                predicate_all_b32x,
                                svsub_s32_x(predicate_all_b32x,
                                            svld1_s32(predicate_all_b32x, (int32_t const *)position_scores),
                                            new_max_low_i32x),
                                delta_floor);
                            svint32_t const delta_high_i32x = svmax_n_s32_x(
                                predicate_all_b32x,
                                svsub_s32_x(
                                    predicate_all_b32x,
                                    svld1_s32(predicate_all_b32x, (int32_t const *)(position_scores + tile_dimension)),
                                    new_max_high_i32x),
                                delta_floor);
                            svuint32_t weight_low_u32x = svreinterpret_u32_s32(
                                nk_exp2_u8_i32x_sme_(svmul_n_s32_x(predicate_all_b32x, delta_low_i32x, scale_fixed)));
                            svuint32_t weight_high_u32x = svreinterpret_u32_s32(
                                nk_exp2_u8_i32x_sme_(svmul_n_s32_x(predicate_all_b32x, delta_high_i32x, scale_fixed)));
                            if (panel_masked) { // hidden keys weigh zero; their possibly wrapped deltas are discarded
                                nk_size_t const position_absolute = panel_start + position_idx;
                                weight_low_u32x = svsel_u32(
                                    nk_attention_visible_sme_(key_begins_low_u32x, key_ends_low_u32x,
                                                              position_absolute),
                                    weight_low_u32x, svdup_u32(0));
                                weight_high_u32x = svsel_u32(
                                    nk_attention_visible_sme_(key_begins_high_u32x, key_ends_high_u32x,
                                                              position_absolute),
                                    weight_high_u32x, svdup_u32(0));
                            }
                            panel_sum_low_u32x = svadd_u32_x(predicate_all_b32x, panel_sum_low_u32x, weight_low_u32x);
                            panel_sum_high_u32x = svadd_u32_x(predicate_all_b32x, panel_sum_high_u32x,
                                                              weight_high_u32x);
                            quantized_low_u32x = svorr_u32_x(
                                predicate_all_b32x, quantized_low_u32x,
                                svlsl_n_u32_x(predicate_all_b32x, weight_low_u32x, (uint64_t)(position_in_quad * 8)));
                            quantized_high_u32x = svorr_u32_x(
                                predicate_all_b32x, quantized_high_u32x,
                                svlsl_n_u32_x(predicate_all_b32x, weight_high_u32x, (uint64_t)(position_in_quad * 8)));
                        }
                        svst1_u32(predicate_all_b32x, (nk_u32_t *)(weights_panel + (quad_idx * 2 + 0) * vector_bytes),
                                  quantized_low_u32x);
                        svst1_u32(predicate_all_b32x, (nk_u32_t *)(weights_panel + (quad_idx * 2 + 1) * vector_bytes),
                                  quantized_high_u32x);
                    }
                    running_sum_low_f32x = svmad_f32_x(predicate_all_b32x, running_sum_low_f32x, correction_low_f32x,
                                                       svcvt_f32_u32_x(predicate_all_b32x, panel_sum_low_u32x));
                    running_sum_high_f32x = svmad_f32_x(predicate_all_b32x, running_sum_high_f32x, correction_high_f32x,
                                                        svcvt_f32_u32_x(predicate_all_b32x, panel_sum_high_u32x));

                    nk_size_t const panel_quad_first = panel_start / 4;
                    // Stage 4: P × V as USMOPA outer products over position quads; drains convert
                    // the exact I32 totals to F32 and fuse the correction FMA.
                    for (nk_size_t channel_tile_idx = 0; channel_tile_idx < channel_tiles; channel_tile_idx += 2) {
                        int const has_second_tile = channel_tile_idx + 1 < channel_tiles;
                        nk_u8_t const *values_tile0 =
                            values_plane + (channel_tile_idx * position_quads_total + panel_quad_first) * vector_bytes;
                        nk_u8_t const *values_tile1 = values_tile0 + position_quads_total * vector_bytes;
                        svzero_za();
                        for (nk_size_t quad_idx = 0; quad_idx < panel_quads; quad_idx++) {
                            svuint8_t const weights_low_u8x = svld1_u8(
                                predicate_all_b8x, weights_panel + (quad_idx * 2 + 0) * vector_bytes);
                            svuint8_t const weights_high_u8x = svld1_u8(
                                predicate_all_b8x, weights_panel + (quad_idx * 2 + 1) * vector_bytes);
                            svint8_t const values_low_i8x = svreinterpret_s8_u8(
                                svld1_u8(predicate_all_b8x, values_tile0 + quad_idx * vector_bytes));
                            svusmopa_za32_u8_m(0, predicate_all_b8x, predicate_all_b8x, weights_low_u8x,
                                               values_low_i8x);
                            svusmopa_za32_u8_m(2, predicate_all_b8x, predicate_all_b8x, weights_high_u8x,
                                               values_low_i8x);
                            if (has_second_tile) {
                                svint8_t const values_high_i8x = svreinterpret_s8_u8(
                                    svld1_u8(predicate_all_b8x, values_tile1 + quad_idx * vector_bytes));
                                svusmopa_za32_u8_m(1, predicate_all_b8x, predicate_all_b8x, weights_low_u8x,
                                                   values_high_i8x);
                                svusmopa_za32_u8_m(3, predicate_all_b8x, predicate_all_b8x, weights_high_u8x,
                                                   values_high_i8x);
                            }
                        }
                        for (nk_size_t slice_idx = 0; slice_idx < tile_dimension; slice_idx++) {
                            nk_size_t const channel_tile0 = channel_tile_idx * tile_dimension + slice_idx;
                            nk_f32_t *accumulator_tile0 = o_acc + channel_tile0 * block_rows_capacity;
                            svfloat32_t o_tile0_low_f32x = svld1_f32(predicate_all_b32x,
                                                                     (float32_t const *)accumulator_tile0);
                            svfloat32_t o_tile0_high_f32x = svld1_f32(
                                predicate_all_b32x, (float32_t const *)(accumulator_tile0 + tile_dimension));
                            o_tile0_low_f32x = svmad_f32_x(
                                predicate_all_b32x, o_tile0_low_f32x, correction_low_f32x,
                                svcvt_f32_s32_x(
                                    predicate_all_b32x,
                                    svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x, 0, (uint32_t)slice_idx)));
                            o_tile0_high_f32x = svmad_f32_x(
                                predicate_all_b32x, o_tile0_high_f32x, correction_high_f32x,
                                svcvt_f32_s32_x(
                                    predicate_all_b32x,
                                    svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x, 2, (uint32_t)slice_idx)));
                            svst1_f32(predicate_all_b32x, (float32_t *)accumulator_tile0, o_tile0_low_f32x);
                            svst1_f32(predicate_all_b32x, (float32_t *)(accumulator_tile0 + tile_dimension),
                                      o_tile0_high_f32x);
                            if (has_second_tile) {
                                nk_size_t const channel_tile1 = (channel_tile_idx + 1) * tile_dimension + slice_idx;
                                nk_f32_t *accumulator_tile1 = o_acc + channel_tile1 * block_rows_capacity;
                                svfloat32_t o_tile1_low_f32x = svld1_f32(predicate_all_b32x,
                                                                         (float32_t const *)accumulator_tile1);
                                svfloat32_t o_tile1_high_f32x = svld1_f32(
                                    predicate_all_b32x, (float32_t const *)(accumulator_tile1 + tile_dimension));
                                o_tile1_low_f32x = svmad_f32_x(
                                    predicate_all_b32x, o_tile1_low_f32x, correction_low_f32x,
                                    svcvt_f32_s32_x(predicate_all_b32x,
                                                    svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x, 1,
                                                                          (uint32_t)slice_idx)));
                                o_tile1_high_f32x = svmad_f32_x(
                                    predicate_all_b32x, o_tile1_high_f32x, correction_high_f32x,
                                    svcvt_f32_s32_x(predicate_all_b32x,
                                                    svread_ver_za32_s32_m(svdup_s32(0), predicate_all_b32x, 3,
                                                                          (uint32_t)slice_idx)));
                                svst1_f32(predicate_all_b32x, (float32_t *)accumulator_tile1, o_tile1_low_f32x);
                                svst1_f32(predicate_all_b32x, (float32_t *)(accumulator_tile1 + tile_dimension),
                                          o_tile1_high_f32x);
                            }
                        }
                    }
                }

                svfloat32_t const inverse_sum_low_f32x = svsel_f32(
                    svcmpgt_n_f32(predicate_all_b32x, running_sum_low_f32x, 0.0f),
                    svdiv_f32_x(predicate_all_b32x, svdup_f32(1.0f), running_sum_low_f32x), svdup_f32(0.0f));
                svfloat32_t const inverse_sum_high_f32x = svsel_f32(
                    svcmpgt_n_f32(predicate_all_b32x, running_sum_high_f32x, 0.0f),
                    svdiv_f32_x(predicate_all_b32x, svdup_f32(1.0f), running_sum_high_f32x), svdup_f32(0.0f));
                // Rows that saw no key keep a zero sum and emit zeros.
                // Finalize: normalize lane-wise, then transpose the channel-major accumulator back
                // to output rows through ZA0, one row-tile × channel-tile block at a time.
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    nk_size_t const tile_row_start = row_tile_idx * tile_dimension;
                    if (tile_row_start >= block_rows) break;
                    nk_size_t const rows_valid = (block_rows - tile_row_start < tile_dimension)
                                                     ? block_rows - tile_row_start
                                                     : tile_dimension;
                    svfloat32_t const inverse_sum_f32x = row_tile_idx == 0 ? inverse_sum_low_f32x
                                                                           : inverse_sum_high_f32x;
                    nk_size_t const first_token = query_first + row_block_start + tile_row_start;
                    if (log_sum_exp) {
                        nk_i32_t row_maxima[nk_attention_max_tile_sme_k];
                        nk_f32_t row_sums[nk_attention_max_tile_sme_k];
                        svst1_s32(predicate_all_b32x, row_maxima,
                                  row_tile_idx == 0 ? running_max_low_i32x : running_max_high_i32x);
                        svst1_f32(predicate_all_b32x, row_sums,
                                  row_tile_idx == 0 ? running_sum_low_f32x : running_sum_high_f32x);
                        for (nk_size_t row_in_tile = 0; row_in_tile < rows_valid; row_in_tile++)
                            log_sum_exp[(first_token + row_in_tile) * head_count + head_idx] =
                                nk_attention_log_sum_exp_serial_((nk_f32_t)row_maxima[row_in_tile] * scale2,
                                                                 row_sums[row_in_tile] / 255.0f);
                    }
                    for (nk_size_t channel_tile_idx = 0; channel_tile_idx < channel_tiles; channel_tile_idx++) {
                        nk_size_t const channel_start = channel_tile_idx * tile_dimension;
                        svbool_t const channel_predicate_b32x = svwhilelt_b32_u64(channel_start, depth);
                        svzero_mask_za(nk_sme_zero_za32_tile_0_k);
                        for (nk_size_t channel_in_tile = 0; channel_in_tile < tile_dimension; channel_in_tile++) {
                            svfloat32_t normalized_f32x = svmul_f32_x(
                                predicate_all_b32x,
                                svld1_f32(predicate_all_b32x,
                                          (float32_t const *)(o_acc +
                                                              (channel_start + channel_in_tile) * block_rows_capacity +
                                                              tile_row_start)),
                                inverse_sum_f32x);
                            svwrite_hor_za32_f32_m(0, (uint32_t)channel_in_tile, predicate_all_b32x, normalized_f32x);
                        }
                        for (nk_size_t row_in_tile = 0; row_in_tile < rows_valid; row_in_tile++) {
                            nk_f32_t *output_row = output + (first_token + row_in_tile) * output_stride_floats +
                                                   head_idx * depth + channel_start;
                            svst1_ver_za32(0, (uint32_t)row_in_tile, channel_predicate_b32x, output_row);
                        }
                    }
                }
            }
        }
    }
}

/** @p values_f32x with finite lanes past BF16's largest clamped to it with their sign, so their
 *  BF16 rounding stays finite; infinities and NaNs pass unchanged. */
NUMKONG_INLINE svfloat32_t nk_attention_backward_clamp_bf16_f32_sme_(svfloat32_t values_f32x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    nk_fui16_t largest;
    largest.bf = NUMKONG_BF16_MAX;
    svuint32_t const largest_u32x = svdup_n_u32((nk_u32_t)largest.u << 16);
    svbool_t const past_b32x = svand_b_z(
        predicate_all_b32x, svacgt_f32(predicate_all_b32x, values_f32x, svreinterpret_f32_u32(largest_u32x)),
        svaclt_f32(predicate_all_b32x, values_f32x, svdup_f32(NUMKONG_F32_INF)));
    return svreinterpret_f32_u32(svsel_u32(
        past_b32x,
        svorr_u32_x(predicate_all_b32x,
                    svand_n_u32_x(predicate_all_b32x, svreinterpret_u32_f32(values_f32x), 0x80000000u), largest_u32x),
        svreinterpret_u32_f32(values_f32x)));
}

/** F32 bit patterns of @p values_f32x rounded to nearest even BF16 in their high halves, NaNs kept
 *  quiet rather than carried into infinity, past @c nk_attention_backward_clamp_bf16_f32_sme_. */
NUMKONG_INLINE svuint32_t nk_attention_round_bf16_sme_(svfloat32_t values_f32x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svuint32_t const bits_u32x = svreinterpret_u32_f32(nk_attention_backward_clamp_bf16_f32_sme_(values_f32x));
    svuint32_t const bias_u32x = svadd_n_u32_x(
        predicate_all_b32x, svand_n_u32_x(predicate_all_b32x, svlsr_n_u32_x(predicate_all_b32x, bits_u32x, 16), 1),
        0x7FFF);
    return svsel_u32(svcmpuo_f32(predicate_all_b32x, values_f32x, values_f32x),
                     svorr_n_u32_x(predicate_all_b32x, bits_u32x, 0x00400000),
                     svadd_u32_x(predicate_all_b32x, bits_u32x, bias_u32x));
}

/** F32 scratch values of the SME backward past its tiles: a block of two vectors of rows, its Qᵀ,
 *  dOᵀ, Q and dO rows at @p depth padded to the vector, the score gradients of a panel, six per-row
 *  values, then a vector-wide key tile's Kᵀ and Vᵀ and its P and dS as key vectors per row. */
NUMKONG_INLINE nk_size_t nk_attention_backward_scratch_f32_sme_(nk_size_t depth) {
    nk_size_t const tile_dimension = nk_cntw_sme_();
    return (5 * nk_size_round_up_to_multiple_(depth, tile_dimension) + nk_attention_panel_sme_k + 6 +
            2 * tile_dimension) *
           2 * tile_dimension;
}

/** BF16 workspace of the SME backward at the forward's tiles: the panel's K and V rows, V as K
 *  tiles and K as V tiles, one block's Q and dO rows, their pair transposes and row pairs, its
 *  per-row values, a key tile's P and dS staging and transposes, and the panel's dS key pairs.
 *  Past the depth or tile height, the pack holds F32 rows and the F32 block scratch serves. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_bf16_sme_(nk_size_t depth) {
    nk_size_t const tile_dimension = nk_cntw_sme_();
    if (depth > nk_attention_max_depth_sme_k || tile_dimension > nk_attention_max_tile_sme_k)
        return nk_attention_backward_scratch_f32_sme_(depth) * sizeof(nk_f32_t);
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const panel = nk_attention_panel_sme_k, rows = nk_attention_backward_rows_sme_k;
    return (4 * panel * depth_padded + 6 * rows * depth_padded + 4 * tile_dimension * tile_dimension +
            2 * rows * tile_dimension + panel * rows) *
               sizeof(nk_u16_t) +
           4 * rows * sizeof(nk_f32_t);
}

/** Scratch of the SME backward, as @c nk_attention_backward_layout_sme_ carves a workspace. */
typedef struct {
    nk_u16_t *key_rows, *value_rows, *values_keyed, *key_pairs;
    nk_u16_t *query_rows, *gradient_rows, *queries_transposed, *gradients_transposed, *query_pairs, *gradient_pairs;
    nk_u16_t *weights, *score_gradients, *weights_transposed, *score_gradients_transposed, *score_gradient_pairs;
    nk_f32_t *log_sum_exp2, *row_dots;
    nk_u32_t *visible_begin, *visible_end;
} nk_attention_backward_scratch_sme_t;

NUMKONG_INLINE nk_attention_backward_scratch_sme_t nk_attention_backward_layout_sme_(
    nk_byte_t *workspace, nk_size_t depth_padded, nk_size_t tile_dimension) NUMKONG_STREAMABLE_ {
    nk_size_t const panel_values = nk_attention_panel_sme_k * depth_padded;
    nk_size_t const block_values = nk_attention_backward_rows_sme_k * depth_padded;
    nk_attention_backward_scratch_sme_t scratch;
    scratch.key_rows = (nk_u16_t *)workspace;
    scratch.value_rows = scratch.key_rows + panel_values, scratch.values_keyed = scratch.value_rows + panel_values;
    scratch.key_pairs = scratch.values_keyed + panel_values, scratch.query_rows = scratch.key_pairs + panel_values;
    scratch.gradient_rows = scratch.query_rows + block_values;
    scratch.queries_transposed = scratch.gradient_rows + block_values;
    scratch.gradients_transposed = scratch.queries_transposed + block_values;
    scratch.query_pairs = scratch.gradients_transposed + block_values;
    scratch.gradient_pairs = scratch.query_pairs + block_values;
    scratch.weights = scratch.gradient_pairs + block_values;
    scratch.score_gradients = scratch.weights + 2 * tile_dimension * tile_dimension;
    scratch.weights_transposed = scratch.score_gradients + 2 * tile_dimension * tile_dimension;
    scratch.score_gradients_transposed = scratch.weights_transposed + nk_attention_backward_rows_sme_k * tile_dimension;
    scratch.score_gradient_pairs = scratch.score_gradients_transposed +
                                   nk_attention_backward_rows_sme_k * tile_dimension;
    scratch.log_sum_exp2 = (nk_f32_t *)(scratch.score_gradient_pairs +
                                        nk_attention_panel_sme_k * nk_attention_backward_rows_sme_k);
    scratch.row_dots = scratch.log_sum_exp2 + nk_attention_backward_rows_sme_k;
    scratch.visible_begin = (nk_u32_t *)(scratch.row_dots + nk_attention_backward_rows_sme_k);
    scratch.visible_end = scratch.visible_begin + nk_attention_backward_rows_sme_k;
    return scratch;
}

/** Re-lays keys @p key_begin up to @p key_end of a 16-bit K and V plane pair, rounded up to whole
 *  tiles: BF16 K rows through the ZA0 transpose the pack wrote, BF16 V rows by @c UZP, then V into
 *  K's tiles through the same transpose and K into V's pair layout by @c ZIP1. */
NUMKONG_INLINE void nk_attention_backward_panel_bf16_sme_(
    nk_u16_t const *keys_plane, nk_u16_t const *values_plane, nk_size_t depth, nk_size_t slot_positions,
    nk_size_t key_begin, nk_size_t key_end, nk_attention_backward_scratch_sme_t const *scratch) NUMKONG_STREAMING_
    __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension), depth_pairs = depth_padded / 2;
    nk_size_t const positions_padded = nk_size_round_up_to_multiple_(slot_positions, vector_elements);
    nk_size_t const panel_keys = nk_size_round_up_to_multiple_(key_end - key_begin, tile_dimension);
    svbool_t const predicate_all_b32x = svptrue_b32(), predicate_all_b16x = svptrue_b16();
    svbool_t const tile_b16x = svwhilelt_b16_u64(0u, tile_dimension);
    for (nk_size_t tile_first = 0; tile_first < panel_keys; tile_first += tile_dimension) {
        nk_u16_t const *tile = keys_plane + (key_begin + tile_first) / tile_dimension * depth_pairs * vector_elements;
        for (nk_size_t pair_first = 0; pair_first < depth_pairs; pair_first += tile_dimension) {
            svbool_t const pairs_b32x = svwhilelt_b32_u64(pair_first, depth_pairs);
            for (nk_size_t pair = pair_first; pair < depth_pairs && pair < pair_first + tile_dimension; pair++)
                svld1_ver_za32(0, (uint32_t)(pair - pair_first), predicate_all_b32x, tile + pair * vector_elements);
            for (nk_size_t row = 0; row < tile_dimension; row++)
                svst1_hor_za32(0, (uint32_t)row, pairs_b32x,
                               scratch->key_rows + (tile_first + row) * depth_padded + 2 * pair_first);
        }
    }
    for (nk_size_t channel_first = 0; channel_first < depth_padded; channel_first += tile_dimension) {
        nk_u16_t const *tile = values_plane + channel_first / tile_dimension * positions_padded / 2 * vector_elements;
        for (nk_size_t pair = 0; 2 * pair < panel_keys; pair++) {
            svuint16_t const pairs_u16x = svld1_u16(predicate_all_b16x,
                                                    tile + (key_begin / 2 + pair) * vector_elements);
            nk_u16_t *even_row = scratch->value_rows + 2 * pair * depth_padded + channel_first;
            svst1_u16(tile_b16x, even_row, svuzp1_u16(pairs_u16x, pairs_u16x));
            svst1_u16(tile_b16x, even_row + depth_padded, svuzp2_u16(pairs_u16x, pairs_u16x));
        }
    }
    for (nk_size_t tile_first = 0; tile_first < panel_keys; tile_first += tile_dimension) {
        nk_u16_t *tile = scratch->values_keyed + tile_first / tile_dimension * depth_pairs * vector_elements;
        for (nk_size_t pair_first = 0; pair_first < depth_pairs; pair_first += tile_dimension) {
            svbool_t const pairs_b32x = svwhilelt_b32_u64(pair_first, depth_pairs);
            for (nk_size_t row = 0; row < tile_dimension; row++)
                svld1_hor_za32(0, (uint32_t)row, pairs_b32x,
                               scratch->value_rows + (tile_first + row) * depth_padded + 2 * pair_first);
            for (nk_size_t pair = pair_first; pair < depth_pairs && pair < pair_first + tile_dimension; pair++)
                svst1_ver_za32(0, (uint32_t)(pair - pair_first), predicate_all_b32x, tile + pair * vector_elements);
        }
    }
    for (nk_size_t channel_first = 0; channel_first < depth_padded; channel_first += tile_dimension) {
        nk_u16_t *tile = scratch->key_pairs +
                         channel_first / tile_dimension * nk_attention_panel_sme_k / 2 * vector_elements;
        for (nk_size_t pair = 0; 2 * pair < panel_keys; pair++) {
            nk_u16_t const *even_row = scratch->key_rows + 2 * pair * depth_padded + channel_first;
            svst1_u16(predicate_all_b16x, tile + pair * vector_elements,
                      svzip1_u16(svld1_u16(tile_b16x, even_row), svld1_u16(tile_b16x, even_row + depth_padded)));
        }
    }
}

/**
 *  @brief Stages @p live_rows rows from @p block_first of a task's (head, row) grid, rows that see
 *      no key of @p key_begin up to @p key_end zero up to whole double row-tiles.
 *
 *  Sets the union of the rows' visible keys clipped to that range, empty when no row sees one,
 *  and each row's O in @p output_rows.
 *
 *  Q copies and dO rounds once into BF16 rows. Their ZA0 transposes are the channel-pair B tiles of
 *  Sᵀ and dPᵀ, and their @c ZIP1 row pairs the B tiles of dK and dV. D = dO · O takes the rounded
 *  dO, so dP − D carries no rounding of dO that D lacks.
 */
NUMKONG_INLINE void nk_attention_backward_rows_bf16_sme_(
    nk_attention_backward_scratch_sme_t const *scratch, nk_bf16_t const *queries, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t head_count,
    nk_size_t depth, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t first_token, nk_size_t first_head, nk_size_t row_count, nk_i64_t first_position, nk_size_t position_count,
    nk_diagonal_band_t band, nk_size_t block_first, nk_size_t live_rows, nk_size_t key_begin, nk_size_t key_end,
    nk_f32_t **query_gradient_rows, nk_f32_t const **output_rows, nk_size_t *range_begin,
    nk_size_t *range_end) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), rows = nk_attention_backward_rows_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension), depth_pairs = depth_padded / 2;
    nk_size_t const staged_rows = nk_size_round_up_to_multiple_(live_rows, 2 * tile_dimension);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    svbool_t const predicate_all_b32x = svptrue_b32();
    svuint32_t const high_halves_u32x = svdup_n_u32(0xFFFF0000u);
    *range_begin = key_end, *range_end = key_begin;
    for (nk_size_t row = 0; row < staged_rows; row++) {
        nk_u16_t *query_row = scratch->query_rows + row * depth_padded;
        nk_u16_t *gradient_row = scratch->gradient_rows + row * depth_padded;
        nk_size_t visible_first = 0, visible_last = 0;
        nk_size_t const flat = block_first + row, row_index = flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count, token = first_token + row_index;
        scratch->row_dots[row] = 0, scratch->log_sum_exp2[row] = 0, query_gradient_rows[row] = 0, output_rows[row] = 0;
        if (row < live_rows)
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &visible_first,
                                        &visible_last);
        if (visible_first < key_begin) visible_first = key_begin;
        if (visible_last > key_end) visible_last = key_end;
        // Rows that see no key of the range stay zero, so their Q and dO never reach a tile
        if (visible_first >= visible_last) {
            visible_first = visible_last = 0;
            for (nk_size_t channel = 0; channel < depth_padded; channel += vector_elements) {
                svbool_t const channels_b16x = svwhilelt_b16_u64(channel, depth_padded);
                svst1_u16(channels_b16x, query_row + channel, svdup_u16(0));
                svst1_u16(channels_b16x, gradient_row + channel, svdup_u16(0));
            }
        }
        else {
            nk_size_t const first_output = token * output_stride_floats + head_index * depth;
            nk_u16_t const *query_source = (nk_u16_t const *)nk_advance_bytes_const_(queries, token * query_stride) +
                                           head_index * depth;
            svfloat32_t dot_f32x = svdup_f32(0.0f);
            for (nk_size_t channel = 0; channel < depth_padded; channel += tile_dimension) {
                svbool_t const channels_b32x = svwhilelt_b32_u64(channel, depth);
                svuint32_t const rounded_u32x = nk_attention_round_bf16_sme_(
                    svld1_f32(channels_b32x, output_gradient + first_output + channel));
                svfloat32_t const gradient_f32x = svreinterpret_f32_u32(
                    svand_u32_x(predicate_all_b32x, rounded_u32x, high_halves_u32x));
                dot_f32x = svmla_f32_x(predicate_all_b32x, dot_f32x, gradient_f32x,
                                       svld1_f32(channels_b32x, output + first_output + channel));
                svst1h_u32(predicate_all_b32x, gradient_row + channel,
                           svlsr_n_u32_x(predicate_all_b32x, rounded_u32x, 16));
            }
            for (nk_size_t channel = 0; channel < depth_padded; channel += vector_elements)
                svst1_u16(svwhilelt_b16_u64(channel, depth_padded), query_row + channel,
                          svld1_u16(svwhilelt_b16_u64(channel, depth), query_source + channel));
            scratch->row_dots[row] = svaddv_f32(predicate_all_b32x, dot_f32x);
            scratch->log_sum_exp2[row] = log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_;
            query_gradient_rows[row] = query_gradient + token * query_gradient_stride_floats + head_index * depth;
            output_rows[row] = output + first_output;
            *range_begin = nk_min_of_two(*range_begin, visible_first),
            *range_end = nk_max_of_two(*range_end, visible_last);
        }
        scratch->visible_begin[row] = (nk_u32_t)visible_first, scratch->visible_end[row] = (nk_u32_t)visible_last;
    }
    if (*range_begin >= *range_end) return;
    for (nk_size_t row_first = 0; row_first < staged_rows; row_first += tile_dimension)
        for (nk_size_t pair_first = 0; pair_first < depth_pairs; pair_first += tile_dimension) {
            svbool_t const pairs_b32x = svwhilelt_b32_u64(pair_first, depth_pairs);
            for (nk_size_t row = 0; row < tile_dimension; row++) {
                nk_size_t const first = (row_first + row) * depth_padded + 2 * pair_first;
                svld1_hor_za32(0, (uint32_t)row, pairs_b32x, scratch->query_rows + first);
                svld1_hor_za32(1, (uint32_t)row, pairs_b32x, scratch->gradient_rows + first);
            }
            for (nk_size_t pair = pair_first; pair < depth_pairs && pair < pair_first + tile_dimension; pair++) {
                nk_size_t const first = 2 * (pair * rows + row_first);
                svst1_ver_za32(0, (uint32_t)(pair - pair_first), predicate_all_b32x,
                               scratch->queries_transposed + first);
                svst1_ver_za32(1, (uint32_t)(pair - pair_first), predicate_all_b32x,
                               scratch->gradients_transposed + first);
            }
        }
    svbool_t const tile_b16x = svwhilelt_b16_u64(0u, tile_dimension);
    for (nk_size_t pair = 0; 2 * pair < staged_rows; pair++)
        for (nk_size_t channel = 0; channel < depth_padded; channel += tile_dimension) {
            nk_size_t const first = 2 * pair * depth_padded + channel, target = 2 * (pair * depth_padded + channel);
            svst1_u16(svptrue_b16(), scratch->query_pairs + target,
                      svzip1_u16(svld1_u16(tile_b16x, scratch->query_rows + first),
                                 svld1_u16(tile_b16x, scratch->query_rows + first + depth_padded)));
            svst1_u16(svptrue_b16(), scratch->gradient_pairs + target,
                      svzip1_u16(svld1_u16(tile_b16x, scratch->gradient_rows + first),
                                 svld1_u16(tile_b16x, scratch->gradient_rows + first + depth_padded)));
        }
}

/** P and dS of the key at @p position against one row-tile, from its Sᵀ and dPᵀ lanes; rows outside
 *  whose band the key falls weigh zero. */
NUMKONG_INLINE void nk_attention_backward_weights_f32_sme_(svfloat32_t scores_f32x, svfloat32_t products_f32x,
                                                           svfloat32_t log_sum_exp2_f32x, svfloat32_t row_dots_f32x,
                                                           svuint32_t begins_u32x, svuint32_t ends_u32x,
                                                           nk_size_t position, svfloat32_t scale_f32x,
                                                           svfloat32_t scale2_f32x, svfloat32_t *weight_f32x,
                                                           svfloat32_t *score_gradient_f32x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svbool_t const visible_b32x = nk_attention_visible_sme_(begins_u32x, ends_u32x, position);
    *weight_f32x = svsel_f32(
        visible_b32x,
        nk_exp2_f32x_sme_(svmla_f32_x(predicate_all_b32x, svneg_f32_x(predicate_all_b32x, log_sum_exp2_f32x),
                                      scores_f32x, scale2_f32x)),
        svdup_f32(0.0f));
    *score_gradient_f32x = svsel_f32(
        visible_b32x,
        svmul_f32_x(predicate_all_b32x,
                    svmul_f32_x(predicate_all_b32x, *weight_f32x,
                                svsub_f32_x(predicate_all_b32x, products_f32x, row_dots_f32x)),
                    scale_f32x),
        svdup_f32(0.0f));
}

/** dS of a vector of rows against one key whose lanes in @p score_gradient_f32x overflowed through
 *  dP or D from finite dO, V and O: dO · (V − O) again, each term a mantissa product under the
 *  largest term's power of two, which @c nk_attention_backward_recentered_serial_ restores with P
 *  and the scale. V takes @p value_high and @p value_low as dPᵀ does and halves with O, so V − O
 *  never overflows; lanes that meet a non-finite operand keep their IEEE result. F32 dO rows sit
 *  @p depth_padded apart from @p gradient_rows. */
NUMKONG_INLINE svfloat32_t nk_attention_backward_recenter_f32_sme_(
    svfloat32_t score_gradient_f32x, svfloat32_t weight_f32x, nk_f32_t const *gradient_rows, nk_size_t depth_padded,
    nk_f32_t const *value_row, nk_f32_t const *const *output_rows, nk_size_t depth, nk_f32_t scale, nk_f32_t value_high,
    nk_f32_t value_low) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svfloat32_t const infinity_f32x = svdup_f32(NUMKONG_F32_INF);
    svbool_t const finite_b32x = svaclt_f32(predicate_all_b32x, score_gradient_f32x, infinity_f32x);
    if (!svptest_any(predicate_all_b32x, svnot_b_z(predicate_all_b32x, finite_b32x))) return score_gradient_f32x;
    nk_f32_t gradients[nk_attention_backward_rows_sme_k], weights[nk_attention_backward_rows_sme_k];
    svst1_f32(predicate_all_b32x, gradients, score_gradient_f32x), svst1_f32(predicate_all_b32x, weights, weight_f32x);
    for (nk_size_t lane = 0; lane < svcntw(); lane++) {
        if (!output_rows[lane] || nk_f32_is_finite_serial_(gradients[lane])) continue;
        svbool_t operands_finite_b32x = predicate_all_b32x;
        svint32_t largest_i32x = svdup_s32(-(1 << 30));
        // The first pass finds the largest term and the operands' finiteness, and discards its sum
        for (int pass = 0; pass < 2; pass++) {
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = svmaxv_s32(predicate_all_b32x, largest_i32x) - FLT_MAX_EXP / 2;
            svfloat32_t sum_f32x = svdup_f32(0.0f), compensation_f32x = svdup_f32(0.0f);
            for (nk_size_t channel = 0; channel < depth; channel += svcntw()) {
                svbool_t const channels_b32x = svwhilelt_b32_u64(channel, depth);
                svfloat32_t const value_f32x = svld1_f32(channels_b32x, value_row + channel);
                svfloat32_t const output_f32x = svld1_f32(channels_b32x, output_rows[lane] + channel);
                svfloat32_t const gradient_f32x = svld1_f32(channels_b32x,
                                                            gradient_rows + lane * depth_padded + channel);
                svfloat32_t const difference_f32x = svsub_f32_x(
                    predicate_all_b32x,
                    svmul_n_f32_x(predicate_all_b32x,
                                  svmul_n_f32_x(predicate_all_b32x, svmul_n_f32_x(predicate_all_b32x, value_f32x, 0.5f),
                                                value_high),
                                  value_low),
                    svmul_n_f32_x(predicate_all_b32x, output_f32x, 0.5f));
                svbool_t const nonzero_b32x = svand_b_z(predicate_all_b32x,
                                                        svcmpne_n_f32(predicate_all_b32x, gradient_f32x, 0.0f),
                                                        svcmpne_n_f32(predicate_all_b32x, difference_f32x, 0.0f));
                svint32_t const gradient_exponents_i32x = svlogb_f32_x(predicate_all_b32x, gradient_f32x);
                svint32_t const difference_exponents_i32x = svlogb_f32_x(predicate_all_b32x, difference_f32x);
                svint32_t const terms_i32x = svadd_n_s32_x(
                    predicate_all_b32x,
                    svadd_s32_x(predicate_all_b32x, gradient_exponents_i32x, difference_exponents_i32x), 1);
                operands_finite_b32x = svand_b_z(
                    predicate_all_b32x, operands_finite_b32x,
                    svand_b_z(predicate_all_b32x, svaclt_f32(predicate_all_b32x, gradient_f32x, infinity_f32x),
                              svaclt_f32(predicate_all_b32x, difference_f32x, infinity_f32x)));
                largest_i32x = svmax_s32_m(nonzero_b32x, largest_i32x, terms_i32x);
                svfloat32_t const mantissas_f32x = svmul_f32_x(
                    predicate_all_b32x,
                    svscale_f32_x(predicate_all_b32x, gradient_f32x,
                                  svneg_s32_x(predicate_all_b32x, gradient_exponents_i32x)),
                    svscale_f32_x(predicate_all_b32x, difference_f32x,
                                  svneg_s32_x(predicate_all_b32x, difference_exponents_i32x)));
                svfloat32_t const term_f32x = svsel_f32(
                    nonzero_b32x,
                    svscale_f32_x(predicate_all_b32x, mantissas_f32x,
                                  svsub_n_s32_x(predicate_all_b32x, terms_i32x, base)),
                    svdup_f32(0.0f));
                svfloat32_t const running_f32x = svadd_f32_x(predicate_all_b32x, sum_f32x, term_f32x);
                svfloat32_t const recovered_f32x = svsub_f32_x(predicate_all_b32x, running_f32x, sum_f32x);
                compensation_f32x = svadd_f32_x(
                    predicate_all_b32x, compensation_f32x,
                    svadd_f32_x(predicate_all_b32x,
                                svsub_f32_x(predicate_all_b32x, sum_f32x,
                                            svsub_f32_x(predicate_all_b32x, running_f32x, recovered_f32x)),
                                svsub_f32_x(predicate_all_b32x, term_f32x, recovered_f32x)));
                sum_f32x = running_f32x;
            }
            if (svptest_any(predicate_all_b32x, svnot_b_z(predicate_all_b32x, operands_finite_b32x))) break;
            if (!pass) continue;
            nk_f32_t sums[nk_attention_backward_rows_sme_k], compensations[nk_attention_backward_rows_sme_k];
            svst1_f32(predicate_all_b32x, sums, sum_f32x),
                svst1_f32(predicate_all_b32x, compensations, compensation_f32x);
            gradients[lane] = nk_attention_backward_recentered_serial_(
                gradients[lane], nk_attention_backward_compensated_serial_(sums, compensations, svcntw()), base,
                weights[lane], scale);
        }
    }
    return svld1_f32(predicate_all_b32x, gradients);
}

/** @c nk_attention_backward_recenter_f32_sme_ over once-rounded BF16 dO rows and a BF16 V row. */
NUMKONG_INLINE svfloat32_t nk_attention_backward_recenter_bf16_sme_(
    svfloat32_t score_gradient_f32x, svfloat32_t weight_f32x, nk_u16_t const *gradient_rows, nk_size_t depth_padded,
    nk_u16_t const *value_row, nk_f32_t const *const *output_rows, nk_size_t depth, nk_f32_t scale) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svfloat32_t const infinity_f32x = svdup_f32(NUMKONG_F32_INF);
    svbool_t const finite_b32x = svaclt_f32(predicate_all_b32x, score_gradient_f32x, infinity_f32x);
    if (!svptest_any(predicate_all_b32x, svnot_b_z(predicate_all_b32x, finite_b32x))) return score_gradient_f32x;
    nk_f32_t gradients[nk_attention_backward_rows_sme_k], weights[nk_attention_backward_rows_sme_k];
    svst1_f32(predicate_all_b32x, gradients, score_gradient_f32x), svst1_f32(predicate_all_b32x, weights, weight_f32x);
    for (nk_size_t lane = 0; lane < svcntw(); lane++) {
        if (!output_rows[lane] || nk_f32_is_finite_serial_(gradients[lane])) continue;
        svbool_t operands_finite_b32x = predicate_all_b32x;
        svint32_t largest_i32x = svdup_s32(-(1 << 30));
        // The first pass finds the largest term and the operands' finiteness, and discards its sum
        for (int pass = 0; pass < 2; pass++) {
            // Terms sum under 2 to half the exponent range, so the small ones stay normal
            nk_i32_t const base = svmaxv_s32(predicate_all_b32x, largest_i32x) - FLT_MAX_EXP / 2;
            svfloat32_t sum_f32x = svdup_f32(0.0f), compensation_f32x = svdup_f32(0.0f);
            for (nk_size_t channel = 0; channel < depth; channel += svcntw()) {
                svbool_t const channels_b32x = svwhilelt_b32_u64(channel, depth);
                svfloat32_t const value_f32x = svreinterpret_f32_u32(
                    svlsl_n_u32_x(predicate_all_b32x, svld1uh_u32(channels_b32x, value_row + channel), 16));
                svfloat32_t const gradient_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(
                    predicate_all_b32x, svld1uh_u32(channels_b32x, gradient_rows + lane * depth_padded + channel), 16));
                svfloat32_t const output_f32x = svld1_f32(channels_b32x, output_rows[lane] + channel);
                svfloat32_t const difference_f32x = svsub_f32_x(predicate_all_b32x,
                                                                svmul_n_f32_x(predicate_all_b32x, value_f32x, 0.5f),
                                                                svmul_n_f32_x(predicate_all_b32x, output_f32x, 0.5f));
                svbool_t const nonzero_b32x = svand_b_z(predicate_all_b32x,
                                                        svcmpne_n_f32(predicate_all_b32x, gradient_f32x, 0.0f),
                                                        svcmpne_n_f32(predicate_all_b32x, difference_f32x, 0.0f));
                svint32_t const gradient_exponents_i32x = svlogb_f32_x(predicate_all_b32x, gradient_f32x);
                svint32_t const difference_exponents_i32x = svlogb_f32_x(predicate_all_b32x, difference_f32x);
                svint32_t const terms_i32x = svadd_n_s32_x(
                    predicate_all_b32x,
                    svadd_s32_x(predicate_all_b32x, gradient_exponents_i32x, difference_exponents_i32x), 1);
                operands_finite_b32x = svand_b_z(
                    predicate_all_b32x, operands_finite_b32x,
                    svand_b_z(predicate_all_b32x, svaclt_f32(predicate_all_b32x, gradient_f32x, infinity_f32x),
                              svaclt_f32(predicate_all_b32x, difference_f32x, infinity_f32x)));
                largest_i32x = svmax_s32_m(nonzero_b32x, largest_i32x, terms_i32x);
                svfloat32_t const mantissas_f32x = svmul_f32_x(
                    predicate_all_b32x,
                    svscale_f32_x(predicate_all_b32x, gradient_f32x,
                                  svneg_s32_x(predicate_all_b32x, gradient_exponents_i32x)),
                    svscale_f32_x(predicate_all_b32x, difference_f32x,
                                  svneg_s32_x(predicate_all_b32x, difference_exponents_i32x)));
                svfloat32_t const term_f32x = svsel_f32(
                    nonzero_b32x,
                    svscale_f32_x(predicate_all_b32x, mantissas_f32x,
                                  svsub_n_s32_x(predicate_all_b32x, terms_i32x, base)),
                    svdup_f32(0.0f));
                svfloat32_t const running_f32x = svadd_f32_x(predicate_all_b32x, sum_f32x, term_f32x);
                svfloat32_t const recovered_f32x = svsub_f32_x(predicate_all_b32x, running_f32x, sum_f32x);
                compensation_f32x = svadd_f32_x(
                    predicate_all_b32x, compensation_f32x,
                    svadd_f32_x(predicate_all_b32x,
                                svsub_f32_x(predicate_all_b32x, sum_f32x,
                                            svsub_f32_x(predicate_all_b32x, running_f32x, recovered_f32x)),
                                svsub_f32_x(predicate_all_b32x, term_f32x, recovered_f32x)));
                sum_f32x = running_f32x;
            }
            if (svptest_any(predicate_all_b32x, svnot_b_z(predicate_all_b32x, operands_finite_b32x))) break;
            if (!pass) continue;
            nk_f32_t sums[nk_attention_backward_rows_sme_k], compensations[nk_attention_backward_rows_sme_k];
            svst1_f32(predicate_all_b32x, sums, sum_f32x),
                svst1_f32(predicate_all_b32x, compensations, compensation_f32x);
            gradients[lane] = nk_attention_backward_recentered_serial_(
                gradients[lane], nk_attention_backward_compensated_serial_(sums, compensations, svcntw()), base,
                weights[lane], scale);
        }
    }
    return svld1_f32(predicate_all_b32x, gradients);
}

/** @c nk_attention_backward_weights_f32_sme_, its overflowed dS taken again by
 *  @c nk_attention_backward_recenter_bf16_sme_ over the row-tile's dO rows from
 *  @p gradient_rows, the key's @p value_row and the row-tile's @p output_rows,
 *  then rounded once to BF16 in the high halves. */
NUMKONG_INLINE void nk_attention_backward_weights_bf16_sme_(
    svfloat32_t scores_f32x, svfloat32_t products_f32x, svfloat32_t log_sum_exp2_f32x, svfloat32_t row_dots_f32x,
    svuint32_t begins_u32x, svuint32_t ends_u32x, nk_size_t position, nk_f32_t scale, svfloat32_t scale2_f32x,
    nk_u16_t const *gradient_rows, nk_u16_t const *value_row, nk_f32_t const *const *output_rows, nk_size_t depth,
    svuint32_t *weight_bits_u32x, svuint32_t *score_gradient_bits_u32x) NUMKONG_STREAMING_ {
    svfloat32_t weight_f32x, score_gradient_f32x;
    nk_attention_backward_weights_f32_sme_(scores_f32x, products_f32x, log_sum_exp2_f32x, row_dots_f32x, begins_u32x,
                                           ends_u32x, position, svdup_f32(scale), scale2_f32x, &weight_f32x,
                                           &score_gradient_f32x);
    score_gradient_f32x = nk_attention_backward_recenter_bf16_sme_(score_gradient_f32x, weight_f32x, gradient_rows,
                                                                   nk_size_round_up_to_multiple_(depth, svcntw()),
                                                                   value_row, output_rows, depth, scale);
    *weight_bits_u32x = nk_attention_round_bf16_sme_(weight_f32x);
    *score_gradient_bits_u32x = nk_attention_round_bf16_sme_(score_gradient_f32x);
}

/** Whether every one of @p count F32 values at @p values is finite. */
NUMKONG_INLINE int nk_attention_backward_finite_f32_sme_(nk_f32_t const *values, nk_size_t count) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svbool_t special_b32x = svpfalse_b();
    for (nk_size_t index = 0; index < count; index += svcntw()) {
        svbool_t const live_b32x = svwhilelt_b32_u64(index, count);
        svbool_t const finite_b32x = svaclt_f32(live_b32x, svld1_f32(live_b32x, values + index),
                                                svdup_f32(NUMKONG_F32_INF));
        special_b32x = svorr_b_z(predicate_all_b32x, special_b32x,
                                 svbic_b_z(predicate_all_b32x, live_b32x, finite_b32x));
    }
    return !svptest_any(predicate_all_b32x, special_b32x);
}

/** Whether every one of @p count BF16 values at @p values is finite. */
NUMKONG_INLINE int nk_attention_backward_finite_bf16_sme_(nk_u16_t const *values, nk_size_t count) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b16x = svptrue_b16();
    svbool_t special_b16x = svpfalse_b();
    for (nk_size_t index = 0; index < count; index += svcnth()) {
        svbool_t const live_b16x = svwhilelt_b16_u64(index, count);
        special_b16x = svorr_b_z(
            predicate_all_b16x, special_b16x,
            svcmpeq_n_u16(live_b16x, svand_n_u16_x(live_b16x, svld1_u16(live_b16x, values + index), 0x7F80), 0x7F80));
    }
    return !svptest_any(predicate_all_b16x, special_b16x);
}

/** Adds to dV and dK of the key at @p position, the tile's key @p key, over the vector of channels
 *  from @p channel at @p value_row and @p key_row, the staged rows that see it, by F32 FMA on their
 *  BF16 P, dS, dO and Q. */
NUMKONG_INLINE void nk_attention_backward_keys_masked_bf16_sme_(nk_attention_backward_scratch_sme_t const *scratch,
                                                                nk_size_t position, nk_size_t key, nk_size_t channel,
                                                                nk_size_t depth, nk_size_t live_rows,
                                                                nk_f32_t *value_row,
                                                                nk_f32_t *key_row) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    svbool_t const predicate_all_b32x = svptrue_b32(), channels_b32x = svwhilelt_b32_u64(channel, depth);
    svfloat32_t value_f32x = svld1_f32(channels_b32x, value_row), key_f32x = svld1_f32(channels_b32x, key_row);
    for (nk_size_t row = 0; row < live_rows; row++) {
        if (position < scratch->visible_begin[row] || position >= scratch->visible_end[row]) continue;
        nk_size_t const lane = 2 * (row / 2 * tile_dimension + key) + row % 2;
        nk_fui32_t weight, gradient;
        weight.u = (nk_u32_t)scratch->weights_transposed[lane] << 16;
        gradient.u = (nk_u32_t)scratch->score_gradients_transposed[lane] << 16;
        svfloat32_t const output_gradient_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(
            predicate_all_b32x, svld1uh_u32(channels_b32x, scratch->gradient_rows + row * depth_padded + channel), 16));
        svfloat32_t const query_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(
            predicate_all_b32x, svld1uh_u32(channels_b32x, scratch->query_rows + row * depth_padded + channel), 16));
        value_f32x = svmla_n_f32_x(predicate_all_b32x, value_f32x, output_gradient_f32x, weight.f);
        key_f32x = svmla_n_f32_x(predicate_all_b32x, key_f32x, query_f32x, gradient.f);
    }
    svst1_f32(channels_b32x, value_row, value_f32x);
    svst1_f32(channels_b32x, key_row, key_f32x);
}

/**
 *  @brief One key tile of an SME backward block: per double row-tile, Sᵀ and dPᵀ as 2×2 widening
 *      BFMOPA tiles of the pack's K tile and the panel's V tile against the rows' channel pairs,
 *      then their weights P and score gradients dS rounded once to BF16, read from ZA rows.
 *
 *  dS lands as key pairs per row for dQ, and P and dS as row pairs per key through the ZA0 and ZA1
 *  transposes; then dV and dK of the tile's keys add as 2×2 BFMOPA tiles over the block's row pairs
 *  into the F32 gradient rows. Keys past @p tile_live weigh zero and are never stored. Unless
 *  @p finite_rows, a row adds only to the keys it sees, by F32 FMA on the same BF16 operands,
 *  wherever some row misses a key. Each row's O at @p output_rows serves
 *  @c nk_attention_backward_recenter_bf16_sme_.
 */
NUMKONG_INLINE void nk_attention_backward_tile_bf16_sme_(nk_attention_backward_scratch_sme_t const *scratch,
                                                         nk_u16_t const *keys_tile, nk_u16_t const *values_tile,
                                                         nk_size_t tile_first, nk_size_t tile_live, nk_size_t key_first,
                                                         nk_size_t depth, nk_size_t live_rows, nk_f32_t scale,
                                                         nk_f32_t scale2, nk_f32_t const *const *output_rows,
                                                         nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows,
                                                         nk_size_t gradient_stride_floats,
                                                         int finite_rows) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), rows = nk_attention_backward_rows_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension), depth_pairs = depth_padded / 2;
    nk_size_t const staged_rows = nk_size_round_up_to_multiple_(live_rows, 2 * tile_dimension);
    svbool_t const predicate_all_b32x = svptrue_b32(), predicate_all_b16x = svptrue_b16();
    svfloat32_t const scale2_f32x = svdup_f32(scale2);
    for (nk_size_t row_first = 0; row_first < staged_rows; row_first += 2 * tile_dimension) {
        svzero_za();
        for (nk_size_t pair = 0; pair < depth_pairs; pair++) {
            nk_u16_t const *queries = scratch->queries_transposed + 2 * (pair * rows + row_first);
            nk_u16_t const *gradients = scratch->gradients_transposed + 2 * (pair * rows + row_first);
            svbfloat16_t const keys_bf16x = svreinterpret_bf16_u16(
                svld1_u16(predicate_all_b16x, keys_tile + pair * vector_elements));
            svbfloat16_t const values_bf16x = svreinterpret_bf16_u16(
                svld1_u16(predicate_all_b16x, values_tile + pair * vector_elements));
            svmopa_za32_bf16_m(0, predicate_all_b16x, predicate_all_b16x, keys_bf16x,
                               svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, queries)));
            svmopa_za32_bf16_m(1, predicate_all_b16x, predicate_all_b16x, keys_bf16x,
                               svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, queries + vector_elements)));
            svmopa_za32_bf16_m(2, predicate_all_b16x, predicate_all_b16x, values_bf16x,
                               svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, gradients)));
            svmopa_za32_bf16_m(3, predicate_all_b16x, predicate_all_b16x, values_bf16x,
                               svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, gradients + vector_elements)));
        }
        nk_size_t const high_first = row_first + tile_dimension;
        svfloat32_t const log_sum_exp2_low_f32x = svld1_f32(predicate_all_b32x, scratch->log_sum_exp2 + row_first);
        svfloat32_t const log_sum_exp2_high_f32x = svld1_f32(predicate_all_b32x, scratch->log_sum_exp2 + high_first);
        svfloat32_t const row_dots_low_f32x = svld1_f32(predicate_all_b32x, scratch->row_dots + row_first);
        svfloat32_t const row_dots_high_f32x = svld1_f32(predicate_all_b32x, scratch->row_dots + high_first);
        svuint32_t const begins_low_u32x = svld1_u32(predicate_all_b32x, scratch->visible_begin + row_first);
        svuint32_t const begins_high_u32x = svld1_u32(predicate_all_b32x, scratch->visible_begin + high_first);
        svuint32_t const ends_low_u32x = svld1_u32(predicate_all_b32x, scratch->visible_end + row_first);
        svuint32_t const ends_high_u32x = svld1_u32(predicate_all_b32x, scratch->visible_end + high_first);
        nk_u16_t const *gradients_low = scratch->gradient_rows + row_first * depth_padded;
        nk_u16_t const *gradients_high = scratch->gradient_rows + high_first * depth_padded;
        for (nk_size_t key = 0; key < tile_dimension; key += 2) {
            svuint32_t weight_low_u32x, weight_high_u32x, first_low_u32x, first_high_u32x, second_low_u32x,
                second_high_u32x;
            nk_u16_t const *first_values = scratch->value_rows + (tile_first - key_first + key) * depth_padded;
            nk_u16_t const *second_values = first_values + depth_padded;
            nk_attention_backward_weights_bf16_sme_(
                svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0, (uint32_t)key),
                svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)key), log_sum_exp2_low_f32x,
                row_dots_low_f32x, begins_low_u32x, ends_low_u32x, tile_first + key, scale, scale2_f32x, gradients_low,
                first_values, output_rows + row_first, depth, &weight_low_u32x, &first_low_u32x);
            nk_attention_backward_weights_bf16_sme_(
                svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1, (uint32_t)key),
                svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)key), log_sum_exp2_high_f32x,
                row_dots_high_f32x, begins_high_u32x, ends_high_u32x, tile_first + key, scale, scale2_f32x,
                gradients_high, first_values, output_rows + high_first, depth, &weight_high_u32x, &first_high_u32x);
            svst1_u16(predicate_all_b16x, scratch->weights + key * vector_elements,
                      svuzp2_u16(svreinterpret_u16_u32(weight_low_u32x), svreinterpret_u16_u32(weight_high_u32x)));
            svst1_u16(predicate_all_b16x, scratch->score_gradients + key * vector_elements,
                      svuzp2_u16(svreinterpret_u16_u32(first_low_u32x), svreinterpret_u16_u32(first_high_u32x)));
            nk_attention_backward_weights_bf16_sme_(
                svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0, (uint32_t)(key + 1)),
                svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)(key + 1)),
                log_sum_exp2_low_f32x, row_dots_low_f32x, begins_low_u32x, ends_low_u32x, tile_first + key + 1, scale,
                scale2_f32x, gradients_low, second_values, output_rows + row_first, depth, &weight_low_u32x,
                &second_low_u32x);
            nk_attention_backward_weights_bf16_sme_(
                svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1, (uint32_t)(key + 1)),
                svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)(key + 1)),
                log_sum_exp2_high_f32x, row_dots_high_f32x, begins_high_u32x, ends_high_u32x, tile_first + key + 1,
                scale, scale2_f32x, gradients_high, second_values, output_rows + high_first, depth, &weight_high_u32x,
                &second_high_u32x);
            svst1_u16(predicate_all_b16x, scratch->weights + (key + 1) * vector_elements,
                      svuzp2_u16(svreinterpret_u16_u32(weight_low_u32x), svreinterpret_u16_u32(weight_high_u32x)));
            svst1_u16(predicate_all_b16x, scratch->score_gradients + (key + 1) * vector_elements,
                      svuzp2_u16(svreinterpret_u16_u32(second_low_u32x), svreinterpret_u16_u32(second_high_u32x)));
            // Key pairs per row lane, the A tiles of dQ
            nk_u16_t *pairs = scratch->score_gradient_pairs +
                              2 * ((tile_first - key_first + key) / 2 * rows + row_first);
            svst1_u16(predicate_all_b16x, pairs,
                      svtrn2_u16(svreinterpret_u16_u32(first_low_u32x), svreinterpret_u16_u32(second_low_u32x)));
            svst1_u16(predicate_all_b16x, pairs + vector_elements,
                      svtrn2_u16(svreinterpret_u16_u32(first_high_u32x), svreinterpret_u16_u32(second_high_u32x)));
        }
        for (nk_size_t key = 0; key < tile_dimension; key++) {
            svld1_hor_za32(0, (uint32_t)key, predicate_all_b32x, scratch->weights + key * vector_elements);
            svld1_hor_za32(1, (uint32_t)key, predicate_all_b32x, scratch->score_gradients + key * vector_elements);
        }
        for (nk_size_t pair = 0; pair < tile_dimension; pair++) {
            nk_size_t const first = 2 * (row_first / 2 + pair) * tile_dimension;
            svst1_ver_za32(0, (uint32_t)pair, predicate_all_b32x, scratch->weights_transposed + first);
            svst1_ver_za32(1, (uint32_t)pair, predicate_all_b32x, scratch->score_gradients_transposed + first);
        }
    }
    // Zero weights of unseen keys times an infinite or NaN Q or dO would still be NaN
    if (!finite_rows && !nk_attention_backward_covered_serial_((nk_i32_t const *)scratch->visible_begin,
                                                               (nk_i32_t const *)scratch->visible_end, live_rows,
                                                               tile_first, tile_first + tile_live)) {
        for (nk_size_t key = 0; key < tile_live; key++)
            for (nk_size_t channel = 0; channel < depth; channel += tile_dimension)
                nk_attention_backward_keys_masked_bf16_sme_(
                    scratch, tile_first + key, key, channel, depth, live_rows,
                    value_gradient_rows + (tile_first + key) * gradient_stride_floats + channel,
                    key_gradient_rows + (tile_first + key) * gradient_stride_floats + channel);
        return;
    }
    nk_size_t const channel_tiles = depth_padded / tile_dimension;
    for (nk_size_t channel_tile = 0; channel_tile < channel_tiles; channel_tile += 2) {
        int const second_tile = channel_tile + 1 < channel_tiles;
        nk_size_t const channel = channel_tile * tile_dimension;
        svzero_za();
        for (nk_size_t pair = 0; 2 * pair < staged_rows; pair++) {
            svbfloat16_t const weights_bf16x = svreinterpret_bf16_u16(
                svld1_u16(predicate_all_b16x, scratch->weights_transposed + 2 * pair * tile_dimension));
            svbfloat16_t const score_gradients_bf16x = svreinterpret_bf16_u16(
                svld1_u16(predicate_all_b16x, scratch->score_gradients_transposed + 2 * pair * tile_dimension));
            nk_u16_t const *gradients = scratch->gradient_pairs + 2 * (pair * depth_padded + channel);
            nk_u16_t const *queries = scratch->query_pairs + 2 * (pair * depth_padded + channel);
            svmopa_za32_bf16_m(0, predicate_all_b16x, predicate_all_b16x, weights_bf16x,
                               svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, gradients)));
            svmopa_za32_bf16_m(2, predicate_all_b16x, predicate_all_b16x, score_gradients_bf16x,
                               svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, queries)));
            if (!second_tile) continue;
            svmopa_za32_bf16_m(1, predicate_all_b16x, predicate_all_b16x, weights_bf16x,
                               svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, gradients + vector_elements)));
            svmopa_za32_bf16_m(3, predicate_all_b16x, predicate_all_b16x, score_gradients_bf16x,
                               svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, queries + vector_elements)));
        }
        svbool_t const low_b32x = svwhilelt_b32_u64(channel, depth);
        svbool_t const high_b32x = svwhilelt_b32_u64(channel + tile_dimension, depth);
        // An empty high tile addresses the row's start, as a pointer past the row is not formed
        nk_size_t const high_offset = channel + tile_dimension < depth ? tile_dimension : 0;
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_f32_t *value_row = value_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            nk_f32_t *key_row = key_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            svst1_f32(low_b32x, value_row,
                      svadd_f32_x(predicate_all_b32x, svld1_f32(low_b32x, value_row),
                                  svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0, (uint32_t)key)));
            svst1_f32(low_b32x, key_row,
                      svadd_f32_x(predicate_all_b32x, svld1_f32(low_b32x, key_row),
                                  svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)key)));
            svst1_f32(high_b32x, value_row + high_offset,
                      svadd_f32_x(predicate_all_b32x, svld1_f32(high_b32x, value_row + high_offset),
                                  svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1, (uint32_t)key)));
            svst1_f32(high_b32x, key_row + high_offset,
                      svadd_f32_x(predicate_all_b32x, svld1_f32(high_b32x, key_row + high_offset),
                                  svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)key)));
        }
    }
}

/** Adds to the dQ row @p query_row, over the vector of channels from @p channel, block row @p row's
 *  score gradients times the panel's keys @p first up to @p last of those it sees, by F32 FMA on
 *  their BF16 values. */
NUMKONG_INLINE void nk_attention_backward_queries_masked_bf16_sme_(nk_attention_backward_scratch_sme_t const *scratch,
                                                                   nk_size_t key_begin, nk_size_t first, nk_size_t last,
                                                                   nk_size_t row, nk_size_t channel, nk_size_t depth,
                                                                   nk_f32_t *query_row) NUMKONG_STREAMING_ {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, svcntw()),
                    rows = nk_attention_backward_rows_sme_k;
    svbool_t const predicate_all_b32x = svptrue_b32(), channels_b32x = svwhilelt_b32_u64(channel, depth);
    svfloat32_t sum_f32x = svld1_f32(channels_b32x, query_row);
    for (nk_size_t position = first; position < last; position++) {
        if (position < scratch->visible_begin[row] || position >= scratch->visible_end[row]) continue;
        nk_size_t const offset = position - key_begin;
        nk_fui32_t gradient;
        gradient.u = (nk_u32_t)scratch->score_gradient_pairs[2 * (offset / 2 * rows + row) + offset % 2] << 16;
        svfloat32_t const key_f32x = svreinterpret_f32_u32(svlsl_n_u32_x(
            predicate_all_b32x, svld1uh_u32(channels_b32x, scratch->key_rows + offset * depth_padded + channel), 16));
        sum_f32x = svmla_n_f32_x(predicate_all_b32x, sum_f32x, key_f32x, gradient.f);
    }
    svst1_f32(channels_b32x, query_row, sum_f32x);
}

/** dQ of a block's rows over the panel's key pairs @p pair_begin up to @p pair_end from key
 *  @p key_begin: 2×2 widening BFMOPA tiles of the rows' dS key pairs against K's key pairs, added
 *  into the F32 rows. Unless @p finite_keys, a row adds only the keys it sees, by F32 FMA on the
 *  same BF16 operands, wherever some row misses a key before @p range_end, the tiles' end. */
NUMKONG_INLINE void nk_attention_backward_queries_bf16_sme_(nk_attention_backward_scratch_sme_t const *scratch,
                                                            nk_size_t key_begin, nk_size_t pair_begin,
                                                            nk_size_t pair_end, nk_size_t range_end, nk_size_t depth,
                                                            nk_size_t live_rows, int finite_keys,
                                                            nk_f32_t *const *query_gradient_rows) NUMKONG_STREAMING_
    __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), rows = nk_attention_backward_rows_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const channel_tiles = depth_padded / tile_dimension;
    svbool_t const predicate_all_b32x = svptrue_b32(), predicate_all_b16x = svptrue_b16();
    // Zero score gradients of unseen keys times an infinite or NaN K would still be NaN
    if (!finite_keys && !nk_attention_backward_covered_serial_((nk_i32_t const *)scratch->visible_begin,
                                                               (nk_i32_t const *)scratch->visible_end, live_rows,
                                                               key_begin + 2 * pair_begin, range_end)) {
        for (nk_size_t row = 0; row < live_rows; row++) {
            if (!query_gradient_rows[row]) continue;
            for (nk_size_t channel = 0; channel < depth; channel += tile_dimension)
                nk_attention_backward_queries_masked_bf16_sme_(scratch, key_begin, key_begin + 2 * pair_begin,
                                                               range_end, row, channel, depth,
                                                               query_gradient_rows[row] + channel);
        }
        return;
    }
    for (nk_size_t row_first = 0; row_first < live_rows; row_first += 2 * tile_dimension)
        for (nk_size_t channel_tile = 0; channel_tile < channel_tiles; channel_tile += 2) {
            int const second_tile = channel_tile + 1 < channel_tiles;
            nk_size_t const channel = channel_tile * tile_dimension;
            nk_u16_t const *keys = scratch->key_pairs + channel_tile * nk_attention_panel_sme_k / 2 * vector_elements;
            svzero_za();
            for (nk_size_t pair = pair_begin; pair < pair_end; pair++) {
                nk_u16_t const *gradients = scratch->score_gradient_pairs + 2 * (pair * rows + row_first);
                svbfloat16_t const low_bf16x = svreinterpret_bf16_u16(svld1_u16(predicate_all_b16x, gradients));
                svbfloat16_t const high_bf16x = svreinterpret_bf16_u16(
                    svld1_u16(predicate_all_b16x, gradients + vector_elements));
                svbfloat16_t const keys_bf16x = svreinterpret_bf16_u16(
                    svld1_u16(predicate_all_b16x, keys + pair * vector_elements));
                svmopa_za32_bf16_m(0, predicate_all_b16x, predicate_all_b16x, low_bf16x, keys_bf16x);
                svmopa_za32_bf16_m(2, predicate_all_b16x, predicate_all_b16x, high_bf16x, keys_bf16x);
                if (!second_tile) continue;
                svbfloat16_t const next_keys_bf16x = svreinterpret_bf16_u16(
                    svld1_u16(predicate_all_b16x, keys + (nk_attention_panel_sme_k / 2 + pair) * vector_elements));
                svmopa_za32_bf16_m(1, predicate_all_b16x, predicate_all_b16x, low_bf16x, next_keys_bf16x);
                svmopa_za32_bf16_m(3, predicate_all_b16x, predicate_all_b16x, high_bf16x, next_keys_bf16x);
            }
            svbool_t const low_b32x = svwhilelt_b32_u64(channel, depth);
            svbool_t const high_b32x = svwhilelt_b32_u64(channel + tile_dimension, depth);
            // An empty high tile addresses the row's start, as a pointer past the row is not formed
            nk_size_t const high_offset = channel + tile_dimension < depth ? tile_dimension : 0;
            // Without a second channel tile the high predicates are empty and store nothing
            for (nk_size_t row = 0; row < tile_dimension && row_first + row < live_rows; row++) {
                if (!query_gradient_rows[row_first + row]) continue;
                nk_f32_t *query_row = query_gradient_rows[row_first + row] + channel;
                svst1_f32(low_b32x, query_row,
                          svadd_f32_x(predicate_all_b32x, svld1_f32(low_b32x, query_row),
                                      svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0, (uint32_t)row)));
                svst1_f32(high_b32x, query_row + high_offset,
                          svadd_f32_x(predicate_all_b32x, svld1_f32(high_b32x, query_row + high_offset),
                                      svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1, (uint32_t)row)));
            }
            for (nk_size_t row = 0; row < tile_dimension && row_first + tile_dimension + row < live_rows; row++) {
                if (!query_gradient_rows[row_first + tile_dimension + row]) continue;
                nk_f32_t *query_row = query_gradient_rows[row_first + tile_dimension + row] + channel;
                svst1_f32(low_b32x, query_row,
                          svadd_f32_x(predicate_all_b32x, svld1_f32(low_b32x, query_row),
                                      svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)row)));
                svst1_f32(high_b32x, query_row + high_offset,
                          svadd_f32_x(predicate_all_b32x, svld1_f32(high_b32x, query_row + high_offset),
                                      svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)row)));
            }
        }
}

/** Zeroes a task's rows: @p key_rows rows of @p depth floats of dK and dV, @p key_stride_floats
 *  apart, and @p query_rows rows of @p query_values floats of dQ, @p query_stride_floats apart. */
NUMKONG_INLINE void nk_attention_backward_zero_sme_(nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows,
                                                    nk_size_t key_stride_floats, nk_size_t key_rows, nk_size_t depth,
                                                    nk_f32_t *query_gradient_rows, nk_size_t query_stride_floats,
                                                    nk_size_t query_rows, nk_size_t query_values) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw();
    for (nk_size_t row = 0; row < key_rows; row++)
        for (nk_size_t channel = 0; channel < depth; channel += tile_dimension) {
            svbool_t const channels_b32x = svwhilelt_b32_u64(channel, depth);
            svst1_f32(channels_b32x, key_gradient_rows + row * key_stride_floats + channel, svdup_f32(0.0f));
            svst1_f32(channels_b32x, value_gradient_rows + row * key_stride_floats + channel, svdup_f32(0.0f));
        }
    for (nk_size_t row = 0; row < query_rows; row++)
        for (nk_size_t channel = 0; channel < query_values; channel += tile_dimension)
            svst1_f32(svwhilelt_b32_u64(channel, query_values),
                      query_gradient_rows + row * query_stride_floats + channel, svdup_f32(0.0f));
}

/** Zeroes the gradient rows of task @p task_index, which its panels then add into. */
NUMKONG_OUTLINED void nk_attention_backward_zero_task_sme_streaming_(
    void const *key_value_packed, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_size_t task_index) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth;
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_attention_backward_zero_sme_(key_gradient + first_gradient, value_gradient + first_gradient,
                                    gradient_stride_floats, key_lengths[segment_index], depth,
                                    query_gradient + query_offsets[segment_index] * query_gradient_stride_floats +
                                        key_value_head_index * head_group_size * depth,
                                    query_gradient_stride_floats,
                                    query_offsets[segment_index + 1] - query_offsets[segment_index],
                                    head_group_size * depth);
}

/** The streaming SME backward of task @p task_index over keys @p key_begin up to @p key_end: the
 *  panel's re-lay, then per block of 128 rows its staging, key tiles and dQ, adding into the task's
 *  gradient rows zeroed by @c nk_attention_backward_zero_task_sme_streaming_. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_backward_keys_bf16_sme_streaming_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_u16_t const *keys_plane, nk_u16_t const *values_plane,
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end, nk_byte_t *workspace) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), rows = nk_attention_backward_rows_sme_k;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension), depth_pairs = depth_padded / 2;
    nk_size_t const position_count = key_lengths[segment_index];
    nk_size_t const row_count = query_offsets[segment_index + 1] - query_offsets[segment_index];
    nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth;
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_attention_backward_scratch_sme_t const scratch = nk_attention_backward_layout_sme_(workspace, depth_padded,
                                                                                          tile_dimension);
    nk_f32_t *query_gradient_rows[nk_attention_backward_rows_sme_k];
    nk_f32_t const *output_rows[nk_attention_backward_rows_sme_k];
    nk_attention_backward_panel_bf16_sme_(keys_plane, values_plane, depth,
                                          nk_attention_pack_slot_serial_(key_offsets, segment_index), key_begin,
                                          key_end, &scratch);
    // dQ reads key rows up to the last tile's end, so the check covers them
    int const finite_keys = nk_attention_backward_finite_bf16_sme_(
        scratch.key_rows, nk_size_round_up_to_multiple_(key_end - key_begin, tile_dimension) * depth_padded);
    for (nk_size_t block_first = 0; block_first < head_group_size * row_count; block_first += rows) {
        nk_size_t const live_rows = head_group_size * row_count - block_first < rows
                                        ? head_group_size * row_count - block_first
                                        : rows;
        nk_size_t range_begin, range_end;
        nk_attention_backward_rows_bf16_sme_(
            &scratch, queries, output, output_gradient, log_sum_exp, query_gradient, head_count, depth, query_stride,
            output_stride, query_gradient_stride, query_offsets[segment_index], key_value_head_index * head_group_size,
            row_count, first_position, position_count, band, block_first, live_rows, key_begin, key_end,
            query_gradient_rows, output_rows, &range_begin, &range_end);
        if (range_begin >= range_end) continue;
        nk_size_t const staged_values = nk_size_round_up_to_multiple_(live_rows, 2 * tile_dimension) * depth_padded;
        int const finite_rows = nk_attention_backward_finite_bf16_sme_(scratch.query_rows, staged_values) &&
                                nk_attention_backward_finite_bf16_sme_(scratch.gradient_rows, staged_values);
        range_begin = key_begin + (range_begin - key_begin) / tile_dimension * tile_dimension;
        nk_size_t tile_first = range_begin;
        for (; tile_first < range_end; tile_first += tile_dimension) {
            nk_size_t const tile_live = range_end - tile_first < tile_dimension ? range_end - tile_first
                                                                                : tile_dimension;
            nk_attention_backward_tile_bf16_sme_(
                &scratch, keys_plane + tile_first / tile_dimension * depth_pairs * vector_elements,
                scratch.values_keyed + (tile_first - key_begin) / tile_dimension * depth_pairs * vector_elements,
                tile_first, tile_live, key_begin, depth, live_rows, scale, scale2, output_rows,
                key_gradient + first_gradient, value_gradient + first_gradient, gradient_stride_floats, finite_rows);
        }
        nk_attention_backward_queries_bf16_sme_(&scratch, key_begin, (range_begin - key_begin) / 2,
                                                (tile_first - key_begin) / 2, tile_first, depth, live_rows, finite_keys,
                                                query_gradient_rows);
    }
}

/** BF16 attention backward on the forward's SME tiles, the AMX design over ZA: per task and
 *  512-key panel, streaming mode for @c nk_attention_backward_keys_bf16_sme_streaming_. */
NUMKONG_INLINE void nk_attention_backward_bf16_sme_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_stride,
    nk_size_t output_stride, nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale,
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end, nk_byte_t *workspace) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const row_values = nk_size_round_up_to_multiple_(depth, nk_cntw_sme_());
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const head_bytes = nk_size_round_up_to_multiple_(slot_positions, nk_cnth_sme_()) * row_values *
                                     sizeof(nk_u16_t);
        nk_byte_t const *keys_head = payload_base + payload_offsets[segment_index] +
                                     task_index % key_value_head_count * head_bytes;
        nk_byte_t const *values_head = keys_head + key_value_head_count * head_bytes;
        nk_start_sme_streaming_();
        nk_attention_backward_zero_task_sme_streaming_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                       head_count, depth, query_offsets, query_gradient_stride,
                                                       key_value_gradient_stride, task_index);
        nk_stop_sme_streaming_();
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_sme_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_sme_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_sme_k;
            nk_start_sme_streaming_();
            nk_attention_backward_keys_bf16_sme_streaming_(
                queries, key_value_packed, (nk_u16_t const *)keys_head, (nk_u16_t const *)values_head, output,
                output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth,
                query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                band, task_index, key_begin, key_end, workspace);
            nk_stop_sme_streaming_();
        }
    }
}

/** The F32 Q rows of a block of the SME F32 backward within @p scratch, which each dtype's driver
 *  stages before @c nk_attention_backward_block_f32_sme_ reads them. */
NUMKONG_INLINE nk_f32_t *nk_attention_backward_query_rows_sme_(nk_f32_t *scratch, nk_size_t depth) NUMKONG_STREAMING_ {
    return scratch + 2 * nk_size_round_up_to_multiple_(depth, svcntw()) * 2 * svcntw();
}

/** Multiplies @p count rows of @p width F32 values, @p stride_floats apart, by @p first and then by
 *  @p second: the tensor scales and plane bases block-scaled gradients take once summed. */
NUMKONG_INLINE void nk_attention_backward_scale_rows_sme_(nk_f32_t *rows, nk_size_t stride_floats, nk_size_t count,
                                                          nk_size_t width, nk_f32_t first,
                                                          nk_f32_t second) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    for (nk_size_t row = 0; row < count; row++)
        for (nk_size_t channel = 0; channel < width; channel += svcntw()) {
            svbool_t const channels_b32x = svwhilelt_b32_u64(channel, width);
            nk_f32_t *target = rows + row * stride_floats + channel;
            svst1_f32(
                channels_b32x, target,
                svmul_n_f32_x(predicate_all_b32x,
                              svmul_n_f32_x(predicate_all_b32x, svld1_f32(channels_b32x, target), first), second));
        }
}

/** 2 to the plane base @p exponent as two F32 factors whose product applies it in two exact steps:
 *  the power itself while it is normal, else 2 to the base plus the planes' headroom, then 2 to
 *  minus the headroom, as @c nk_scale_f32_serial_ rounds once but for results that flush. A plane
 *  exponent is normal, so its base sits at most the headroom below F32's smallest normal one. */
NUMKONG_INLINE void nk_attention_backward_powers_sme_(nk_i32_t exponent, nk_f32_t *high,
                                                      nk_f32_t *low) NUMKONG_STREAMABLE_ {
    nk_i32_t const smallest_normal_exponent = 1 - nk_f32_exponent_serial_(NUMKONG_F32_MIN);
    int const deep = exponent < smallest_normal_exponent;
    *high = nk_scale_f32_serial_(1, deep ? exponent + nk_cross_scaled_headroom_k : exponent);
    *low = deep ? nk_scale_f32_serial_(1, -nk_cross_scaled_headroom_k) : 1;
}

/** Stages rows @p block_first up to @p block_first + @p live_rows of a task's (head, row) grid as
 *  F32 dO rows beside the staged Q rows, rows that see no key of @p key_begin up to @p key_end zero
 *  in both, then their transposes through ZA0 and ZA1; sets D = dO · O, each row's score multiplier
 *  @p score_scale times 2 to @p score_exponent and its query base, its power past F32's normal
 *  range kept apart for the scores, and the union of their visible keys clipped to that range,
 *  empty when no row sees one. Q rows stay under their @p query_bases, when given, whose powers
 *  land in @p query_high and @p query_low for dK, and each row's O in @p output_rows. */
NUMKONG_INLINE void nk_attention_backward_rows_f32_sme_(
    nk_f32_t *scratch, nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp,
    nk_f32_t *query_gradient, nk_size_t head_count, nk_size_t depth, nk_size_t output_stride,
    nk_size_t query_gradient_stride, nk_size_t first_token, nk_size_t first_head, nk_size_t row_count,
    nk_i64_t first_position, nk_size_t position_count, nk_diagonal_band_t band, nk_size_t block_first,
    nk_size_t live_rows, nk_size_t key_begin, nk_size_t key_end, nk_f32_t score_scale, nk_i32_t score_exponent,
    nk_i32_t const *query_bases, nk_f32_t **query_gradient_rows, nk_f32_t const **output_rows, nk_f32_t *query_high,
    nk_f32_t *query_low, nk_size_t *range_begin, nk_size_t *range_end) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), rows = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_f32_t *queries_transposed = scratch, *gradients_transposed = scratch + depth_padded * rows;
    nk_f32_t *query_rows = gradients_transposed + depth_padded * rows,
             *gradient_rows = query_rows + rows * depth_padded;
    nk_f32_t *log_sum_exp2 = gradient_rows + rows * depth_padded + nk_attention_panel_sme_k * rows;
    nk_f32_t *row_dots = log_sum_exp2 + rows;
    nk_u32_t *visible_begin = (nk_u32_t *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_f32_t *row_scale2 = (nk_f32_t *)(visible_end + rows), *row_shifts = row_scale2 + rows;
    svbool_t const predicate_all_b32x = svptrue_b32();
    *range_begin = key_end, *range_end = key_begin;
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t *query_row = query_rows + row * depth_padded, *gradient_row = gradient_rows + row * depth_padded;
        nk_size_t visible_first = 0, visible_last = 0;
        nk_size_t const flat = block_first + row, row_index = flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count, token = first_token + row_index;
        row_dots[row] = 0, log_sum_exp2[row] = 0, row_scale2[row] = 0, row_shifts[row] = 1;
        query_gradient_rows[row] = 0, output_rows[row] = 0, query_high[row] = 1, query_low[row] = 1;
        if (row < live_rows)
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &visible_first,
                                        &visible_last);
        if (visible_first < key_begin) visible_first = key_begin;
        if (visible_last > key_end) visible_last = key_end;
        // Rows that see no key of the range stay zero, so their Q and dO never reach a tile
        if (visible_first >= visible_last) {
            visible_first = visible_last = 0;
            for (nk_size_t channel = 0; channel < depth_padded; channel += tile_dimension)
                svst1_f32(predicate_all_b32x, query_row + channel, svdup_f32(0.0f)),
                    svst1_f32(predicate_all_b32x, gradient_row + channel, svdup_f32(0.0f));
        }
        else {
            nk_size_t const first_output = token * output_stride_floats + head_index * depth;
            svfloat32_t dot_f32x = svdup_f32(0.0f);
            for (nk_size_t channel = 0; channel < depth_padded; channel += tile_dimension) {
                svbool_t const channels_b32x = svwhilelt_b32_u64(channel, depth);
                svfloat32_t const gradient_f32x = svld1_f32(channels_b32x, output_gradient + first_output + channel);
                dot_f32x = svmla_f32_x(predicate_all_b32x, dot_f32x, gradient_f32x,
                                       svld1_f32(channels_b32x, output + first_output + channel));
                svst1_f32(predicate_all_b32x, gradient_row + channel, gradient_f32x);
            }
            row_dots[row] = svaddv_f32(predicate_all_b32x, dot_f32x);
            nk_i32_t const query_base = query_bases ? query_bases[row] : 0;
            nk_i32_t const exponent = score_exponent + query_base;
            // Scores take 2 to the shift twice, so both multipliers stay normal F32 powers
            nk_i32_t const normal_exponent = exponent + nk_f32_exponent_serial_(score_scale);
            nk_i32_t const largest = nk_f32_exponent_serial_(NUMKONG_F32_MIN), smallest = 1 - largest;
            nk_i32_t const excess = normal_exponent > largest    ? normal_exponent - largest
                                    : normal_exponent < smallest ? normal_exponent - smallest
                                                                 : 0;
            nk_i32_t const kept = excess / 2, shift = excess - kept;
            row_scale2[row] = nk_scale_f32_serial_(score_scale, exponent - 2 * shift);
            row_shifts[row] = nk_scale_f32_serial_(1, shift);
            nk_attention_backward_powers_sme_(query_base, query_high + row, query_low + row);
            log_sum_exp2[row] = log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_;
            query_gradient_rows[row] = query_gradient + token * query_gradient_stride_floats + head_index * depth;
            output_rows[row] = output + first_output;
            *range_begin = nk_min_of_two(*range_begin, visible_first),
            *range_end = nk_max_of_two(*range_end, visible_last);
        }
        visible_begin[row] = (nk_u32_t)visible_first, visible_end[row] = (nk_u32_t)visible_last;
    }
    if (*range_begin >= *range_end) return;
    for (nk_size_t row_first = 0; row_first < rows; row_first += tile_dimension)
        for (nk_size_t channel = 0; channel < depth_padded; channel += tile_dimension) {
            for (nk_size_t row = 0; row < tile_dimension; row++) {
                nk_size_t const first = (row_first + row) * depth_padded + channel;
                svld1_hor_za32(0, (uint32_t)row, predicate_all_b32x, query_rows + first);
                svld1_hor_za32(1, (uint32_t)row, predicate_all_b32x, gradient_rows + first);
            }
            for (nk_size_t lane = 0; lane < tile_dimension; lane++) {
                nk_size_t const first = (channel + lane) * rows + row_first;
                svst1_ver_za32(0, (uint32_t)lane, predicate_all_b32x, queries_transposed + first);
                svst1_ver_za32(1, (uint32_t)lane, predicate_all_b32x, gradients_transposed + first);
            }
        }
}

/** P and dS of the key at @p position against one row-tile, from its Sᵀ lanes taking each
 *  row's @p shifts_f32x twice and its dPᵀ lanes the value plane's power as @p product_high
 *  times @p product_low, then dS rebuilt by @c nk_attention_backward_recenter_f32_sme_
 *  where it overflowed. */
NUMKONG_INLINE void nk_attention_backward_scores_f32_sme_(
    svfloat32_t scores_f32x, svfloat32_t products_f32x, svfloat32_t log_sum_exp2_f32x, svfloat32_t row_dots_f32x,
    svuint32_t begins_u32x, svuint32_t ends_u32x, svfloat32_t scale2_f32x, svfloat32_t shifts_f32x, nk_size_t position,
    nk_f32_t const *gradient_rows, nk_size_t depth_padded, nk_f32_t const *value_row,
    nk_f32_t const *const *output_rows, nk_size_t depth, nk_f32_t scale, nk_f32_t product_high, nk_f32_t product_low,
    svfloat32_t *weight_f32x, svfloat32_t *score_gradient_f32x) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    scores_f32x = svmul_f32_x(predicate_all_b32x, svmul_f32_x(predicate_all_b32x, scores_f32x, shifts_f32x),
                              shifts_f32x);
    // The value plane's power applies to dPᵀ as serial's does, in two exact steps
    products_f32x = svmul_n_f32_x(predicate_all_b32x, svmul_n_f32_x(predicate_all_b32x, products_f32x, product_high),
                                  product_low);
    nk_attention_backward_weights_f32_sme_(scores_f32x, products_f32x, log_sum_exp2_f32x, row_dots_f32x, begins_u32x,
                                           ends_u32x, position, svdup_f32(scale), scale2_f32x, weight_f32x,
                                           score_gradient_f32x);
    *score_gradient_f32x = nk_attention_backward_recenter_f32_sme_(*score_gradient_f32x, *weight_f32x, gradient_rows,
                                                                   depth_padded, value_row, output_rows, depth, scale,
                                                                   product_high, product_low);
}

/** Adds to dV and dK of the key at @p position over the vector of channels from @p channel at
 *  @p value_row and @p key_row, the staged rows that see it, by F32 FMA. Row weights sit
 *  @p weights_stride apart from @p weights; dK takes Q · dS before the query powers. */
NUMKONG_INLINE void nk_attention_backward_keys_masked_f32_sme_(
    nk_f32_t const *query_rows, nk_f32_t const *gradient_rows, nk_f32_t const *weights, nk_size_t weights_stride,
    nk_f32_t const *score_gradients, nk_f32_t const *query_high, nk_f32_t const *query_low,
    nk_u32_t const *visible_begin, nk_u32_t const *visible_end, nk_size_t position, nk_size_t channel, nk_size_t depth,
    nk_size_t live_rows, nk_f32_t *value_row, nk_f32_t *key_row) NUMKONG_STREAMING_ {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, svcntw());
    svbool_t const predicate_all_b32x = svptrue_b32(), channels_b32x = svwhilelt_b32_u64(channel, depth);
    svfloat32_t value_f32x = svld1_f32(channels_b32x, value_row), key_f32x = svld1_f32(channels_b32x, key_row);
    for (nk_size_t row = 0; row < live_rows; row++) {
        if (position < visible_begin[row] || position >= visible_end[row]) continue;
        value_f32x = svmla_n_f32_x(predicate_all_b32x, value_f32x,
                                   svld1_f32(predicate_all_b32x, gradient_rows + row * depth_padded + channel),
                                   weights[row * weights_stride]);
        svfloat32_t const query_f32x = svmul_n_f32_x(
            predicate_all_b32x, svld1_f32(predicate_all_b32x, query_rows + row * depth_padded + channel),
            score_gradients[row]);
        key_f32x = svmla_n_f32_x(predicate_all_b32x, key_f32x,
                                 svmul_n_f32_x(predicate_all_b32x, query_f32x, query_high[row]), query_low[row]);
    }
    svst1_f32(channels_b32x, value_row, value_f32x);
    svst1_f32(channels_b32x, key_row, key_f32x);
}

/**
 *  @brief One key tile of an F32 SME backward block, as wide as the streaming vector: Kᵀ and Vᵀ
 *      through ZA0 and ZA1, then Sᵀ and dPᵀ as FMOPA tiles of them against the block's transposed
 *      Q and dO, two row-tiles at once.
 *
 *  P and dS of each key overwrite its ZA rows, leave dS for dQ in the panel's score gradients and
 *  land as key vectors per row through vertical reads, dS times each row's query base. dV and dK
 *  then add as FMOPA tiles over the block's rows into the F32 gradient rows. Keys past
 *  @p tile_live load as zeros, weigh zero and are never stored. Unless @p finite_rows, a row adds
 *  only to the keys it sees, by F32 FMA, wherever some row misses a key. Q rows stay under their
 *  bases, which dS takes for dK as @p query_high times @p query_low; @p output_rows serve
 *  @c nk_attention_backward_recenter_f32_sme_.
 */
NUMKONG_INLINE void nk_attention_backward_tile_f32_sme_(nk_f32_t *scratch, nk_f32_t const *keys, nk_f32_t const *values,
                                                        nk_size_t tile_first, nk_size_t tile_live, nk_size_t key_first,
                                                        nk_size_t depth, nk_size_t live_rows, nk_f32_t scale,
                                                        nk_f32_t product_high, nk_f32_t product_low,
                                                        nk_f32_t const *query_high, nk_f32_t const *query_low,
                                                        nk_f32_t const *const *output_rows, nk_f32_t *key_gradient_rows,
                                                        nk_f32_t *value_gradient_rows, nk_size_t gradient_stride_floats,
                                                        int finite_rows) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), rows = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_f32_t const *queries_transposed = scratch, *gradients_transposed = scratch + depth_padded * rows;
    nk_f32_t const *query_rows = gradients_transposed + depth_padded * rows;
    nk_f32_t const *gradient_rows = query_rows + rows * depth_padded;
    nk_f32_t *score_gradients = scratch + 4 * depth_padded * rows;
    nk_f32_t const *log_sum_exp2 = score_gradients + nk_attention_panel_sme_k * rows;
    nk_f32_t const *row_dots = log_sum_exp2 + rows;
    nk_u32_t const *visible_begin = (nk_u32_t const *)(row_dots + rows), *visible_end = visible_begin + rows;
    nk_f32_t const *row_scale2 = (nk_f32_t const *)(visible_end + rows), *row_shifts = row_scale2 + rows;
    nk_f32_t *keys_transposed = (nk_f32_t *)row_shifts + rows;
    nk_f32_t *values_transposed = keys_transposed + depth_padded * tile_dimension;
    nk_f32_t *weights_transposed = values_transposed + depth_padded * tile_dimension;
    nk_f32_t *score_gradients_transposed = weights_transposed + rows * tile_dimension;
    nk_f32_t const *tile_keys = keys + (tile_first - key_first) * depth;
    nk_f32_t const *tile_values = values + (tile_first - key_first) * depth;
    svbool_t const predicate_all_b32x = svptrue_b32();
    for (nk_size_t channel = 0; channel < depth_padded; channel += tile_dimension) {
        svbool_t const channels_b32x = svwhilelt_b32_u64(channel, depth);
        for (nk_size_t key = 0; key < tile_dimension; key++) {
            svbool_t const live_b32x = key < tile_live ? channels_b32x : svpfalse_b();
            nk_size_t const offset = (key < tile_live ? key : 0) * depth + channel;
            svld1_hor_za32(0, (uint32_t)key, live_b32x, tile_keys + offset);
            svld1_hor_za32(1, (uint32_t)key, live_b32x, tile_values + offset);
        }
        for (nk_size_t lane = 0; lane < tile_dimension; lane++) {
            svst1_ver_za32(0, (uint32_t)lane, predicate_all_b32x, keys_transposed + (channel + lane) * tile_dimension);
            svst1_ver_za32(1, (uint32_t)lane, predicate_all_b32x,
                           values_transposed + (channel + lane) * tile_dimension);
        }
    }
    svzero_za();
    for (nk_size_t channel = 0; channel < depth; channel++) {
        svfloat32_t const keys_f32x = svld1_f32(predicate_all_b32x, keys_transposed + channel * tile_dimension);
        svfloat32_t const values_f32x = svld1_f32(predicate_all_b32x, values_transposed + channel * tile_dimension);
        nk_f32_t const *queries = queries_transposed + channel * rows,
                       *gradients = gradients_transposed + channel * rows;
        svmopa_za32_f32_m(0, predicate_all_b32x, predicate_all_b32x, keys_f32x, svld1_f32(predicate_all_b32x, queries));
        svmopa_za32_f32_m(1, predicate_all_b32x, predicate_all_b32x, keys_f32x,
                          svld1_f32(predicate_all_b32x, queries + tile_dimension));
        svmopa_za32_f32_m(2, predicate_all_b32x, predicate_all_b32x, values_f32x,
                          svld1_f32(predicate_all_b32x, gradients));
        svmopa_za32_f32_m(3, predicate_all_b32x, predicate_all_b32x, values_f32x,
                          svld1_f32(predicate_all_b32x, gradients + tile_dimension));
    }
    svfloat32_t const log_sum_exp2_low_f32x = svld1_f32(predicate_all_b32x, log_sum_exp2);
    svfloat32_t const log_sum_exp2_high_f32x = svld1_f32(predicate_all_b32x, log_sum_exp2 + tile_dimension);
    svfloat32_t const row_dots_low_f32x = svld1_f32(predicate_all_b32x, row_dots);
    svfloat32_t const row_dots_high_f32x = svld1_f32(predicate_all_b32x, row_dots + tile_dimension);
    svuint32_t const begins_low_u32x = svld1_u32(predicate_all_b32x, visible_begin);
    svuint32_t const begins_high_u32x = svld1_u32(predicate_all_b32x, visible_begin + tile_dimension);
    svuint32_t const ends_low_u32x = svld1_u32(predicate_all_b32x, visible_end);
    svuint32_t const ends_high_u32x = svld1_u32(predicate_all_b32x, visible_end + tile_dimension);
    svfloat32_t const scale2_low_f32x = svld1_f32(predicate_all_b32x, row_scale2);
    svfloat32_t const scale2_high_f32x = svld1_f32(predicate_all_b32x, row_scale2 + tile_dimension);
    svfloat32_t const shifts_low_f32x = svld1_f32(predicate_all_b32x, row_shifts);
    svfloat32_t const shifts_high_f32x = svld1_f32(predicate_all_b32x, row_shifts + tile_dimension);
    nk_f32_t const *gradients_high = gradient_rows + tile_dimension * depth_padded;
    for (nk_size_t key = 0; key < tile_dimension; key++) {
        nk_f32_t const *value_row = tile_values + (key < tile_live ? key : 0) * depth;
        svfloat32_t weight_low_f32x, weight_high_f32x, gradient_low_f32x, gradient_high_f32x;
        nk_attention_backward_scores_f32_sme_(
            svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0, (uint32_t)key),
            svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)key), log_sum_exp2_low_f32x,
            row_dots_low_f32x, begins_low_u32x, ends_low_u32x, scale2_low_f32x, shifts_low_f32x, tile_first + key,
            gradient_rows, depth_padded, value_row, output_rows, depth, scale, product_high, product_low,
            &weight_low_f32x, &gradient_low_f32x);
        nk_attention_backward_scores_f32_sme_(
            svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1, (uint32_t)key),
            svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)key), log_sum_exp2_high_f32x,
            row_dots_high_f32x, begins_high_u32x, ends_high_u32x, scale2_high_f32x, shifts_high_f32x, tile_first + key,
            gradients_high, depth_padded, value_row, output_rows + tile_dimension, depth, scale, product_high,
            product_low, &weight_high_f32x, &gradient_high_f32x);
        if (key < tile_live) {
            nk_f32_t *strip = score_gradients + (tile_first - key_first + key) * rows;
            svst1_f32(predicate_all_b32x, strip, gradient_low_f32x);
            svst1_f32(predicate_all_b32x, strip + tile_dimension, gradient_high_f32x);
        }
        svwrite_hor_za32_f32_m(0, (uint32_t)key, predicate_all_b32x, weight_low_f32x);
        svwrite_hor_za32_f32_m(1, (uint32_t)key, predicate_all_b32x, weight_high_f32x);
        svwrite_hor_za32_f32_m(2, (uint32_t)key, predicate_all_b32x, gradient_low_f32x);
        svwrite_hor_za32_f32_m(3, (uint32_t)key, predicate_all_b32x, gradient_high_f32x);
    }
    // dS times a query base can overflow or fall below normal where dS · Q does not, so such tiles
    // take Q first
    svbool_t scaled_out_of_range_b32x = svpfalse_b();
    svfloat32_t const infinity_f32x = svdup_f32(NUMKONG_F32_INF);
    svfloat32_t const smallest_normal_f32x = svdup_f32(
        nk_f32_power_of_two_serial_(1 - nk_f32_exponent_serial_(NUMKONG_F32_MIN)));
    for (nk_size_t row = 0; row < tile_dimension; row++) {
        nk_size_t const high = tile_dimension + row;
        svst1_ver_za32(0, (uint32_t)row, predicate_all_b32x, weights_transposed + row * tile_dimension);
        svst1_ver_za32(1, (uint32_t)row, predicate_all_b32x, weights_transposed + high * tile_dimension);
        svfloat32_t const low_f32x = svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)row);
        svfloat32_t const high_f32x = svread_ver_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)row);
        svfloat32_t const scaled_low_f32x = svmul_n_f32_x(
            predicate_all_b32x, svmul_n_f32_x(predicate_all_b32x, low_f32x, query_high[row]), query_low[row]);
        svfloat32_t const scaled_high_f32x = svmul_n_f32_x(
            predicate_all_b32x, svmul_n_f32_x(predicate_all_b32x, high_f32x, query_high[high]), query_low[high]);
        scaled_out_of_range_b32x = svorr_b_z(
            predicate_all_b32x, scaled_out_of_range_b32x,
            svbic_b_z(predicate_all_b32x, svaclt_f32(predicate_all_b32x, low_f32x, infinity_f32x),
                      svaclt_f32(predicate_all_b32x, scaled_low_f32x, infinity_f32x)));
        scaled_out_of_range_b32x = svorr_b_z(
            predicate_all_b32x, scaled_out_of_range_b32x,
            svbic_b_z(predicate_all_b32x, svaclt_f32(predicate_all_b32x, high_f32x, infinity_f32x),
                      svaclt_f32(predicate_all_b32x, scaled_high_f32x, infinity_f32x)));
        scaled_out_of_range_b32x = svorr_b_z(
            predicate_all_b32x, scaled_out_of_range_b32x,
            svand_b_z(predicate_all_b32x, svaclt_f32(predicate_all_b32x, scaled_low_f32x, smallest_normal_f32x),
                      svcmpne_n_f32(predicate_all_b32x, low_f32x, 0.0f)));
        scaled_out_of_range_b32x = svorr_b_z(
            predicate_all_b32x, scaled_out_of_range_b32x,
            svand_b_z(predicate_all_b32x, svaclt_f32(predicate_all_b32x, scaled_high_f32x, smallest_normal_f32x),
                      svcmpne_n_f32(predicate_all_b32x, high_f32x, 0.0f)));
        svst1_f32(predicate_all_b32x, score_gradients_transposed + row * tile_dimension, scaled_low_f32x);
        svst1_f32(predicate_all_b32x, score_gradients_transposed + high * tile_dimension, scaled_high_f32x);
    }
    // Zero weights of unseen keys times an infinite or NaN Q or dO would still be NaN
    if (svptest_any(predicate_all_b32x, scaled_out_of_range_b32x) ||
        (!finite_rows &&
         !nk_attention_backward_covered_serial_((nk_i32_t const *)visible_begin, (nk_i32_t const *)visible_end,
                                                live_rows, tile_first, tile_first + tile_live))) {
        for (nk_size_t key = 0; key < tile_live; key++)
            for (nk_size_t channel = 0; channel < depth; channel += tile_dimension)
                nk_attention_backward_keys_masked_f32_sme_(
                    query_rows, gradient_rows, weights_transposed + key, tile_dimension,
                    score_gradients + (tile_first - key_first + key) * rows, query_high, query_low, visible_begin,
                    visible_end, tile_first + key, channel, depth, live_rows,
                    value_gradient_rows + (tile_first + key) * gradient_stride_floats + channel,
                    key_gradient_rows + (tile_first + key) * gradient_stride_floats + channel);
        return;
    }
    for (nk_size_t channel = 0; channel < depth_padded; channel += 2 * tile_dimension) {
        int const second_tile = channel + tile_dimension < depth_padded;
        svzero_za();
        // Rows past the live ones hold zeros and weigh zero, so they add nothing
        for (nk_size_t row = 0; row < live_rows; row++) {
            svfloat32_t const weights_f32x = svld1_f32(predicate_all_b32x, weights_transposed + row * tile_dimension);
            svfloat32_t const score_gradients_f32x = svld1_f32(predicate_all_b32x,
                                                               score_gradients_transposed + row * tile_dimension);
            nk_f32_t const *gradient_row = gradient_rows + row * depth_padded + channel;
            nk_f32_t const *query_row = query_rows + row * depth_padded + channel;
            svmopa_za32_f32_m(0, predicate_all_b32x, predicate_all_b32x, weights_f32x,
                              svld1_f32(predicate_all_b32x, gradient_row));
            svmopa_za32_f32_m(1, predicate_all_b32x, predicate_all_b32x, score_gradients_f32x,
                              svld1_f32(predicate_all_b32x, query_row));
            if (!second_tile) continue;
            svmopa_za32_f32_m(2, predicate_all_b32x, predicate_all_b32x, weights_f32x,
                              svld1_f32(predicate_all_b32x, gradient_row + tile_dimension));
            svmopa_za32_f32_m(3, predicate_all_b32x, predicate_all_b32x, score_gradients_f32x,
                              svld1_f32(predicate_all_b32x, query_row + tile_dimension));
        }
        svbool_t const low_b32x = svwhilelt_b32_u64(channel, depth);
        svbool_t const high_b32x = svwhilelt_b32_u64(channel + tile_dimension, depth);
        // An empty high tile addresses the row's start, as a pointer past the row is not formed
        nk_size_t const high_offset = channel + tile_dimension < depth ? tile_dimension : 0;
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_f32_t *value_row = value_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            nk_f32_t *key_row = key_gradient_rows + (tile_first + key) * gradient_stride_floats + channel;
            svst1_f32(low_b32x, value_row,
                      svadd_f32_x(predicate_all_b32x, svld1_f32(low_b32x, value_row),
                                  svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0, (uint32_t)key)));
            svst1_f32(low_b32x, key_row,
                      svadd_f32_x(predicate_all_b32x, svld1_f32(low_b32x, key_row),
                                  svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1, (uint32_t)key)));
            if (!second_tile) continue;
            svst1_f32(high_b32x, value_row + high_offset,
                      svadd_f32_x(predicate_all_b32x, svld1_f32(high_b32x, value_row + high_offset),
                                  svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)key)));
            svst1_f32(high_b32x, key_row + high_offset,
                      svadd_f32_x(predicate_all_b32x, svld1_f32(high_b32x, key_row + high_offset),
                                  svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)key)));
        }
    }
}

/** dQ of the block's rows over keys @p range_begin up to @p range_end as FMOPA tiles of the panel's
 *  score gradients, a vector of rows per key, against F32 key rows @p depth apart, two row-tiles by
 *  two channel tiles at once, added into the non-null @p query_gradient_rows. */
NUMKONG_INLINE void nk_attention_backward_queries_tile_f32_sme_(nk_f32_t const *keys, nk_size_t key_first,
                                                                nk_size_t range_begin, nk_size_t range_end,
                                                                nk_size_t depth, nk_f32_t const *score_gradients,
                                                                nk_f32_t *const *query_gradient_rows) NUMKONG_STREAMING_
    __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), rows = 2 * tile_dimension;
    svbool_t const predicate_all_b32x = svptrue_b32();
    for (nk_size_t channel = 0; channel < depth; channel += 2 * tile_dimension) {
        svbool_t const low_b32x = svwhilelt_b32_u64(channel, depth);
        svbool_t const high_b32x = svwhilelt_b32_u64(channel + tile_dimension, depth);
        // An empty high tile addresses the row's start, as a pointer past the row is not formed
        nk_size_t const high_offset = channel + tile_dimension < depth ? tile_dimension : 0;
        svzero_za();
        for (nk_size_t position = range_begin; position < range_end; position++) {
            nk_f32_t const *key_row = keys + (position - key_first) * depth + channel;
            nk_f32_t const *gradients = score_gradients + (position - key_first) * rows;
            svfloat32_t const low_keys_f32x = svld1_f32(low_b32x, key_row);
            svfloat32_t const high_keys_f32x = svld1_f32(high_b32x, key_row + high_offset);
            svfloat32_t const low_rows_f32x = svld1_f32(predicate_all_b32x, gradients);
            svfloat32_t const high_rows_f32x = svld1_f32(predicate_all_b32x, gradients + tile_dimension);
            svmopa_za32_f32_m(0, predicate_all_b32x, predicate_all_b32x, low_rows_f32x, low_keys_f32x);
            svmopa_za32_f32_m(1, predicate_all_b32x, predicate_all_b32x, high_rows_f32x, low_keys_f32x);
            svmopa_za32_f32_m(2, predicate_all_b32x, predicate_all_b32x, low_rows_f32x, high_keys_f32x);
            svmopa_za32_f32_m(3, predicate_all_b32x, predicate_all_b32x, high_rows_f32x, high_keys_f32x);
        }
        for (nk_size_t row = 0; row < tile_dimension; row++) {
            nk_f32_t *low_row = query_gradient_rows[row], *high_row = query_gradient_rows[tile_dimension + row];
            if (low_row) {
                svst1_f32(low_b32x, low_row + channel,
                          svadd_f32_x(predicate_all_b32x, svld1_f32(low_b32x, low_row + channel),
                                      svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 0, (uint32_t)row)));
                svst1_f32(high_b32x, low_row + channel + high_offset,
                          svadd_f32_x(predicate_all_b32x, svld1_f32(high_b32x, low_row + channel + high_offset),
                                      svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 2, (uint32_t)row)));
            }
            if (high_row) {
                svst1_f32(low_b32x, high_row + channel,
                          svadd_f32_x(predicate_all_b32x, svld1_f32(low_b32x, high_row + channel),
                                      svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 1, (uint32_t)row)));
                svst1_f32(high_b32x, high_row + channel + high_offset,
                          svadd_f32_x(predicate_all_b32x, svld1_f32(high_b32x, high_row + channel + high_offset),
                                      svread_hor_za32_f32_m(svdup_f32(0.0f), predicate_all_b32x, 3, (uint32_t)row)));
            }
        }
    }
}

/** dQ of four block rows from @p first_row over keys @p range_begin up to @p range_end: the staged
 *  score gradients, a broadcast per row and key, times F32 key rows by the vector. Unless
 *  @p finite_keys, a row adds only the keys it sees wherever one of the four misses a key. */
NUMKONG_INLINE void nk_attention_backward_queries_f32_sme_(nk_f32_t const *keys, nk_size_t key_first,
                                                           nk_size_t range_begin, nk_size_t range_end, nk_size_t depth,
                                                           nk_f32_t const *score_gradients,
                                                           nk_u32_t const *visible_begin, nk_u32_t const *visible_end,
                                                           int finite_keys, nk_size_t first_row,
                                                           nk_f32_t *const *query_gradient_rows) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw(), rows = 2 * tile_dimension;
    svbool_t const predicate_all_b32x = svptrue_b32();
    nk_f32_t *row0 = query_gradient_rows[first_row], *row1 = query_gradient_rows[first_row + 1];
    nk_f32_t *row2 = query_gradient_rows[first_row + 2], *row3 = query_gradient_rows[first_row + 3];
    // Rows past the live ones load and store under empty predicates, aimed at a local
    nk_f32_t idle = 0;
    int masked = 0;
    for (nk_size_t row = 0; !finite_keys && row < 4; row++)
        masked |= query_gradient_rows[first_row + row] &&
                  !nk_attention_backward_covered_serial_((nk_i32_t const *)visible_begin + first_row + row,
                                                         (nk_i32_t const *)visible_end + first_row + row, 1,
                                                         range_begin, range_end);
    for (nk_size_t channel = 0; channel < depth; channel += tile_dimension) {
        svbool_t const channels_b32x = svwhilelt_b32_u64(channel, depth);
        svbool_t const live0_b32x = row0 ? channels_b32x : svpfalse_b(),
                       live1_b32x = row1 ? channels_b32x : svpfalse_b();
        svbool_t const live2_b32x = row2 ? channels_b32x : svpfalse_b(),
                       live3_b32x = row3 ? channels_b32x : svpfalse_b();
        svfloat32_t sum0_f32x = svld1_f32(live0_b32x, row0 ? row0 + channel : &idle);
        svfloat32_t sum1_f32x = svld1_f32(live1_b32x, row1 ? row1 + channel : &idle);
        svfloat32_t sum2_f32x = svld1_f32(live2_b32x, row2 ? row2 + channel : &idle);
        svfloat32_t sum3_f32x = svld1_f32(live3_b32x, row3 ? row3 + channel : &idle);
        for (nk_size_t position = range_begin; position < range_end; position++) {
            svfloat32_t const key_f32x = svld1_f32(channels_b32x, keys + (position - key_first) * depth + channel);
            nk_f32_t const *gradients = score_gradients + (position - key_first) * rows + first_row;
            nk_u32_t const *begins = visible_begin + first_row, *ends = visible_end + first_row;
            if (!masked || (begins[0] <= position && position < ends[0]))
                sum0_f32x = svmla_n_f32_x(predicate_all_b32x, sum0_f32x, key_f32x, gradients[0]);
            if (!masked || (begins[1] <= position && position < ends[1]))
                sum1_f32x = svmla_n_f32_x(predicate_all_b32x, sum1_f32x, key_f32x, gradients[1]);
            if (!masked || (begins[2] <= position && position < ends[2]))
                sum2_f32x = svmla_n_f32_x(predicate_all_b32x, sum2_f32x, key_f32x, gradients[2]);
            if (!masked || (begins[3] <= position && position < ends[3]))
                sum3_f32x = svmla_n_f32_x(predicate_all_b32x, sum3_f32x, key_f32x, gradients[3]);
        }
        svst1_f32(live0_b32x, row0 ? row0 + channel : &idle, sum0_f32x);
        svst1_f32(live1_b32x, row1 ? row1 + channel : &idle, sum1_f32x);
        svst1_f32(live2_b32x, row2 ? row2 + channel : &idle, sum2_f32x);
        svst1_f32(live3_b32x, row3 ? row3 + channel : &idle, sum3_f32x);
    }
}

/**
 *  @brief One block of two vectors of rows from @p block_first of task @p task_index's (head, row)
 *      grid against keys @p key_begin up to @p key_end, whose F32 rows start at @p keys and
 *      @p values, @p depth apart, once the caller staged its live Q rows as F32 at
 *      @c nk_attention_backward_query_rows_sme_.
 *
 *  Its staging, vector-wide key tiles and dQ, adding into the task's zeroed gradients. Scores take
 *  @p score_scale times 2 to @p score_exponent and each row's entry of @p query_bases, when given,
 *  and dPᵀ 2 to @p value_exponent, so block-scaled callers fold their plane bases in as serial
 *  does; @p finite_keys tells whether the range's key rows are all finite.
 */
NUMKONG_INLINE void nk_attention_backward_block_f32_sme_(
    nk_f32_t *scratch, void const *key_value_packed, nk_f32_t const *keys, nk_f32_t const *values, int finite_keys,
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_f32_t score_scale, nk_i32_t score_exponent,
    nk_i32_t const *query_bases, nk_i32_t value_exponent, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end, nk_size_t block_first) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const tile_dimension = svcntw(), rows = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const position_count = key_lengths[segment_index];
    nk_size_t const row_count = query_offsets[segment_index + 1] - query_offsets[segment_index];
    nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth;
    nk_size_t const head_group_size = head_count / key_value_head_count, grid_rows = head_group_size * row_count;
    nk_size_t const live_rows = grid_rows - block_first < rows ? grid_rows - block_first : rows;
    nk_f32_t const *query_rows = nk_attention_backward_query_rows_sme_(scratch, depth);
    nk_f32_t const *score_gradients = query_rows + 2 * rows * depth_padded;
    nk_f32_t const *log_sum_exp2 = score_gradients + nk_attention_panel_sme_k * rows;
    nk_u32_t const *visible_begin = (nk_u32_t const *)(log_sum_exp2 + 2 * rows), *visible_end = visible_begin + rows;
    // Two vectors of rows stay within the tile blocks' 128 rows up to the widest 2048-bit vector
    nk_f32_t *query_gradient_rows[nk_attention_backward_rows_sme_k];
    nk_f32_t const *output_rows[nk_attention_backward_rows_sme_k];
    nk_f32_t query_high[nk_attention_backward_rows_sme_k], query_low[nk_attention_backward_rows_sme_k];
    nk_size_t range_begin, range_end;
    nk_attention_backward_rows_f32_sme_(
        scratch, output, output_gradient, log_sum_exp, query_gradient, head_count, depth, output_stride,
        query_gradient_stride, query_offsets[segment_index], key_value_head_index * head_group_size, row_count,
        first_position, position_count, band, block_first, live_rows, key_begin, key_end, score_scale, score_exponent,
        query_bases, query_gradient_rows, output_rows, query_high, query_low, &range_begin, &range_end);
    if (range_begin >= range_end) return;
    nk_f32_t product_high, product_low;
    nk_attention_backward_powers_sme_(value_exponent, &product_high, &product_low);
    int const finite_rows = nk_attention_backward_finite_f32_sme_(query_rows, 2 * rows * depth_padded);
    for (nk_size_t tile_first = range_begin; tile_first < range_end; tile_first += tile_dimension)
        nk_attention_backward_tile_f32_sme_(
            scratch, keys, values, tile_first, nk_min_of_two(tile_dimension, range_end - tile_first), key_begin, depth,
            live_rows, scale, product_high, product_low, query_high, query_low, output_rows,
            key_gradient + first_gradient, value_gradient + first_gradient, gradient_stride_floats, finite_rows);
    // Zero dS of unseen keys times an infinite or NaN K would still be NaN
    if (finite_keys ||
        nk_attention_backward_covered_serial_((nk_i32_t const *)visible_begin, (nk_i32_t const *)visible_end, live_rows,
                                              range_begin, range_end))
        nk_attention_backward_queries_tile_f32_sme_(keys, key_begin, range_begin, range_end, depth, score_gradients,
                                                    query_gradient_rows);
    else
        for (nk_size_t row = 0; row < live_rows; row += 4)
            nk_attention_backward_queries_f32_sme_(keys, key_begin, range_begin, range_end, depth, score_gradients,
                                                   visible_begin, visible_end, finite_keys, row, query_gradient_rows);
}

/** The streaming F32 SME backward of task @p task_index over keys @p key_begin up to @p key_end of
 *  the pack's F32 rows at @p keys and @p values, read in place: each block's BF16 query rows widen
 *  for @c nk_attention_backward_block_f32_sme_, adding into the task's zeroed gradient rows. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_backward_keys_f32_sme_streaming_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *keys, nk_f32_t const *values,
    nk_f32_t const *output, nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth,
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t task_index,
    nk_size_t key_begin, nk_size_t key_end, nk_f32_t *scratch) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_size_t const tile_dimension = svcntw(), rows = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const first_token = query_offsets[segment_index],
                    row_count = query_offsets[segment_index + 1] - first_token;
    nk_size_t const head_group_size = head_count / key_value_head_count, grid_rows = head_group_size * row_count;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_sme_(scratch, depth);
    svbool_t const predicate_all_b32x = svptrue_b32();
    int const finite_keys = nk_attention_backward_finite_f32_sme_(keys, (key_end - key_begin) * depth);
    for (nk_size_t block_first = 0; block_first < grid_rows; block_first += rows) {
        for (nk_size_t row = 0; row < rows && block_first + row < grid_rows; row++) {
            nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
            nk_u16_t const *source = (nk_u16_t const *)nk_advance_bytes_const_(queries, token * query_stride) +
                                     (key_value_head_index * head_group_size + flat / row_count) * depth;
            for (nk_size_t channel = 0; channel < depth_padded; channel += tile_dimension)
                svst1_f32(
                    predicate_all_b32x, query_rows + row * depth_padded + channel,
                    svreinterpret_f32_u32(svlsl_n_u32_x(
                        predicate_all_b32x, svld1uh_u32(svwhilelt_b32_u64(channel, depth), source + channel), 16)));
        }
        nk_attention_backward_block_f32_sme_(scratch, key_value_packed, keys, values, finite_keys, output,
                                             output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
                                             head_count, depth, query_offsets, output_stride, query_gradient_stride,
                                             key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, 0,
                                             NUMKONG_NULL, 0, band, task_index, key_begin, key_end, block_first);
    }
}

/** BF16 attention backward past the SME tiles, over the serial F32 rows the pack then holds: per
 *  task and 512-key panel, streaming mode for @c nk_attention_backward_keys_f32_sme_streaming_. */
NUMKONG_INLINE void nk_attention_backward_f32_sme_(
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_stride,
    nk_size_t output_stride, nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale,
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end, nk_f32_t *scratch) {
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
        nk_size_t const head_floats = nk_attention_pack_slot_serial_(key_offsets, segment_index) * depth;
        nk_f32_t const *keys_head = (nk_f32_t const *)(payload_base + payload_offsets[segment_index]) +
                                    task_index % key_value_head_count * head_floats;
        nk_f32_t const *values_head = keys_head + key_value_head_count * head_floats;
        nk_start_sme_streaming_();
        nk_attention_backward_zero_task_sme_streaming_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                       head_count, depth, query_offsets, query_gradient_stride,
                                                       key_value_gradient_stride, task_index);
        nk_stop_sme_streaming_();
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_sme_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_sme_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_sme_k;
            nk_start_sme_streaming_();
            nk_attention_backward_keys_f32_sme_streaming_(
                queries, key_value_packed, keys_head + key_begin * depth, values_head + key_begin * depth, output,
                output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth,
                query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                band, task_index, key_begin, key_end, scratch);
            nk_stop_sme_streaming_();
        }
    }
}

/** Stores the first @p count of the F16 elements in @p values_u16x as F32 times @p factor at
 *  @p destination. */
NUMKONG_INLINE void nk_attention_widen_f16_sme_(svuint16_t values_u16x, nk_size_t count, nk_f32_t factor,
                                                nk_f32_t *destination) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw();
    svbool_t const predicate_all_b32x = svptrue_b32();
    svst1_f32(
        svwhilelt_b32_u64(0u, count), destination,
        svmul_n_f32_x(predicate_all_b32x,
                      svcvt_f32_f16_x(predicate_all_b32x, svreinterpret_f16_u32(svunpklo_u32(values_u16x))), factor));
    if (count > tile_dimension)
        svst1_f32(svwhilelt_b32_u64(tile_dimension, count), destination + tile_dimension,
                  svmul_n_f32_x(predicate_all_b32x,
                                svcvt_f32_f16_x(predicate_all_b32x, svreinterpret_f16_u32(svunpkhi_u32(values_u16x))),
                                factor));
}

/** Decodes an NVFP4 row of @p depth elements, a multiple of 16, times their UE4M3 block scales and
 *  @p factor into F32 @p destination, zero up to @p padded; exact for a unit @p factor. */
NUMKONG_INLINE void nk_attention_widen_nvfp4_sme_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                  nk_size_t padded, nk_f32_t factor,
                                                  nk_f32_t *destination) NUMKONG_STREAMING_ {
    nk_size_t const vector_elements = svcnth();
    for (nk_size_t first = 0; first < padded; first += vector_elements) {
        nk_size_t const count = depth > first ? nk_min_of_two(vector_elements, depth - first) : 0;
        nk_attention_widen_f16_sme_(count ? nk_decode_row_nvfp4_sme_(codes, scales, first, count) : svdup_n_u16(0),
                                    padded - first, factor, destination + first);
    }
}

/** Decodes keys @p key_begin up to @p key_end of an SME NVFP4 key and value plane pair of
 *  @p positions_padded positions into F32 rows @p depth apart: per key tile and channel tile, the
 *  byte codes through the E2M1 table times their F16 block scales, exactly, into ZA0 rows as
 *  channels, out as positions; per value channel tile, each position pair's codes and scales, then
 *  times @p value_tensor_scale. */
NUMKONG_INLINE void nk_attention_unpack_nvfp4_sme_(nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                   nk_size_t depth, nk_size_t positions_padded, nk_size_t key_begin,
                                                   nk_size_t key_end, nk_f32_t value_tensor_scale, nk_f32_t *keys,
                                                   nk_f32_t *values) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), depth_pairs = depth / 2;
    nk_size_t const unit_bytes = nk_attention_unit_bytes_nvfp4_sme_(depth, tile_dimension);
    nk_size_t const pairs = positions_padded / 2, value_tile_bytes = pairs * (vector_elements + 2);
    svbool_t const predicate_all_b32x = svptrue_b32();
    svuint16x2_t const table_u16x = nk_table16_u16_sme_(nk_nvfp4_table_data_sme_);
    for (nk_size_t tile_first = key_begin - key_begin % tile_dimension; tile_first < key_end;
         tile_first += tile_dimension) {
        nk_u8_t const *tile_codes = keys_plane + tile_first / tile_dimension * tile_dimension * unit_bytes;
        nk_u8_t const *tile_scales = tile_codes + depth_pairs * vector_elements;
        nk_size_t const lane_begin = tile_first < key_begin ? key_begin - tile_first : 0;
        nk_size_t const lane_end = nk_min_of_two(tile_dimension, key_end - tile_first);
        for (nk_size_t channel_first = 0; channel_first < depth; channel_first += tile_dimension) {
            for (nk_size_t step = 0; step < tile_dimension / 2; step++) {
                nk_size_t const pair = channel_first / 2 + step;
                svuint32_t const values_u32x = svreinterpret_u32_f16(
                    nk_nvfp4_b_vector_sme_(table_u16x, tile_codes + pair * vector_elements,
                                           nk_nvfp4_tile_factors_sme_(tile_scales + pair / 8 * tile_dimension)));
                svwrite_hor_za32_f32_m(0, (uint32_t)(2 * step), predicate_all_b32x,
                                       svcvt_f32_f16_x(predicate_all_b32x, svreinterpret_f16_u32(values_u32x)));
                svwrite_hor_za32_f32_m(0, (uint32_t)(2 * step + 1), predicate_all_b32x,
                                       svcvt_f32_f16_x(predicate_all_b32x, svreinterpret_f16_u32(svlsr_n_u32_x(
                                                                               predicate_all_b32x, values_u32x, 16))));
            }
            for (nk_size_t lane = lane_begin; lane < lane_end; lane++)
                svst1_ver_za32(0, (uint32_t)lane, svwhilelt_b32_u64(channel_first, depth),
                               keys + (tile_first + lane - key_begin) * depth + channel_first);
        }
    }
    for (nk_size_t channel_first = 0; channel_first < depth; channel_first += tile_dimension) {
        nk_u8_t const *tile_codes = values_plane + channel_first / tile_dimension * value_tile_bytes;
        nk_u8_t const *tile_scales = tile_codes + pairs * vector_elements;
        svbool_t const channels_b32x = svwhilelt_b32_u64(channel_first, depth);
        for (nk_size_t pair = key_begin / 2; 2 * pair < key_end; pair++) {
            svuint32_t const values_u32x = svreinterpret_u32_f16(
                nk_nvfp4_b_vector_sme_(table_u16x, tile_codes + pair * vector_elements,
                                       nk_attention_value_scales_nvfp4_sme_(tile_scales + pair * 2, 1)));
            svfloat32_t const even_f32x = svcvt_f32_f16_x(predicate_all_b32x, svreinterpret_f16_u32(values_u32x));
            svfloat32_t const odd_f32x = svcvt_f32_f16_x(
                predicate_all_b32x, svreinterpret_f16_u32(svlsr_n_u32_x(predicate_all_b32x, values_u32x, 16)));
            if (2 * pair >= key_begin)
                svst1_f32(channels_b32x, values + (2 * pair - key_begin) * depth + channel_first,
                          svmul_n_f32_x(predicate_all_b32x, even_f32x, value_tensor_scale));
            if (2 * pair + 1 < key_end)
                svst1_f32(channels_b32x, values + (2 * pair + 1 - key_begin) * depth + channel_first,
                          svmul_n_f32_x(predicate_all_b32x, odd_f32x, value_tensor_scale));
        }
    }
}

/** F32 panel rows of keys and values beside the F32 block scratch, which block-scaled SME packs
 *  decode into at every depth. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_f32_sme_(nk_size_t depth) {
    return (2 * nk_attention_panel_sme_k * depth + nk_attention_backward_scratch_f32_sme_(depth)) * sizeof(nk_f32_t);
}

/** The streaming NVFP4 SME backward of task @p task_index over keys @p key_begin up to @p key_end:
 *  keys and values decode to F32 rows at @p rows, from the SME tiles where @p positions_padded is
 *  set and from serial's raw rows otherwise, then per block the query rows exactly, for
 *  @c nk_attention_backward_block_f32_sme_, adding into the task's zeroed gradient rows. The last
 *  panel applies the key tensor scale to dQ, as serial does, and the query tensor scale to dK
 *  once summed, where serial applies it to every term. */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_backward_keys_nvfp4_sme_streaming_(
    nk_nvfp4_cref_t const *queries, void const *key_value_packed, nk_u8_t const *keys_plane,
    nk_u8_t const *values_plane, nk_size_t positions_padded, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets, nk_size_t query_stride,
    nk_size_t output_stride, nk_size_t query_gradient_stride, nk_size_t key_value_gradient_stride, nk_f32_t scale,
    nk_f32_t score_scale, nk_i32_t score_exponent, nk_f32_t query_tensor_scale, nk_diagonal_band_t band,
    nk_size_t task_index, nk_size_t key_begin, nk_size_t key_end, nk_f32_t *rows) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count;
    nk_size_t const segment_index = task_index / key_value_head_count,
                    key_value_head_index = task_index % key_value_head_count;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, header->segments);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, header->segments);
    nk_size_t const tile_dimension = svcntw(), block_rows = 2 * tile_dimension, row_bytes = depth / 2 + depth / 16;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const first_token = query_offsets[segment_index],
                    row_count = query_offsets[segment_index + 1] - first_token;
    nk_size_t const head_group_size = head_count / key_value_head_count, grid_rows = head_group_size * row_count;
    nk_size_t const query_scales_stride = query_stride / 8;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_sme_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_sme_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_sme_(scratch, depth);
    if (positions_padded)
        nk_attention_unpack_nvfp4_sme_(keys_plane, values_plane, depth, positions_padded, key_begin, key_end,
                                       header->value_tensor_scale, keys, values);
    else
        for (nk_size_t position = key_begin; position < key_end; position++) {
            nk_u8_t const *key_row = keys_plane + position * row_bytes,
                          *value_row = values_plane + position * row_bytes;
            nk_attention_widen_nvfp4_sme_(key_row, key_row + depth / 2, depth, depth, 1,
                                          keys + (position - key_begin) * depth);
            nk_attention_widen_nvfp4_sme_(value_row, value_row + depth / 2, depth, depth, header->value_tensor_scale,
                                          values + (position - key_begin) * depth);
        }
    int const finite_keys = nk_attention_backward_finite_f32_sme_(keys, (key_end - key_begin) * depth);
    for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
        for (nk_size_t row = 0; row < block_rows && block_first + row < grid_rows; row++) {
            nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
            nk_size_t const head_index = key_value_head_index * head_group_size + flat / row_count;
            nk_attention_widen_nvfp4_sme_(
                (nk_u8_t const *)queries->elements + token * query_stride + head_index * depth / 2,
                (nk_u8_t const *)queries->scales + token * query_scales_stride + head_index * depth / 16, depth,
                depth_padded, 1, query_rows + row * depth_padded);
        }
        nk_attention_backward_block_f32_sme_(scratch, key_value_packed, keys, values, finite_keys, output,
                                             output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
                                             head_count, depth, query_offsets, output_stride, query_gradient_stride,
                                             key_value_gradient_stride, scale, score_scale, score_exponent,
                                             NUMKONG_NULL, 0, band, task_index, key_begin, key_end, block_first);
    }
    if (key_end < key_lengths[segment_index]) return;
    nk_attention_backward_scale_rows_sme_(
        query_gradient + first_token * query_gradient_stride_floats + key_value_head_index * head_group_size * depth,
        query_gradient_stride_floats, row_count, head_group_size * depth, header->key_tensor_scale, 1);
    nk_attention_backward_scale_rows_sme_(
        key_gradient + key_offsets[segment_index] * gradient_stride_floats + key_value_head_index * depth,
        gradient_stride_floats, key_lengths[segment_index], depth, query_tensor_scale, 1);
}

/** NVFP4 attention backward on SME: per task and 512-key panel, streaming mode for
 *  @c nk_attention_backward_keys_nvfp4_sme_streaming_, over the SME tiles below the depth and
 *  tile limits and serial's raw rows past them, under the forward's folded score scale. */
NUMKONG_INLINE void nk_attention_backward_nvfp4_sme_(
    nk_nvfp4_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, nk_f32_t *rows) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const tile_dimension = nk_cntw_sme_();
    int const tiled = depth <= nk_attention_max_depth_sme_k && tile_dimension <= nk_attention_max_tile_sme_k;
    nk_size_t const unit_bytes = tiled ? nk_attention_unit_bytes_nvfp4_sme_(depth, tile_dimension)
                                       : depth / 2 + depth / 16;
    nk_f32_t const query_tensor_scale = nk_cross_tensor_scale_serial_(queries->tensor_scale);
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(query_tensor_scale,
                                                                           header->key_tensor_scale);
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const positions_padded = tiled ? nk_size_round_up_to_multiple_(slot_positions, 2 * tile_dimension)
                                                 : 0;
        nk_size_t const plane_bytes = (tiled ? positions_padded : slot_positions) * unit_bytes;
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                    task_index % key_value_head_count * plane_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * plane_bytes;
        nk_start_sme_streaming_();
        nk_attention_backward_zero_task_sme_streaming_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                       head_count, depth, query_offsets, query_gradient_stride,
                                                       key_value_gradient_stride, task_index);
        nk_stop_sme_streaming_();
        // An empty segment takes one empty panel, whose tail scales dQ by the key tensor scale
        for (nk_size_t key_begin = 0; key_begin == 0 || key_begin < key_lengths[segment_index];
             key_begin += nk_attention_panel_sme_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_sme_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_sme_k;
            nk_start_sme_streaming_();
            nk_attention_backward_keys_nvfp4_sme_streaming_(
                queries, key_value_packed, keys_plane, values_plane, positions_padded, output, output_gradient,
                log_sum_exp, query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets,
                query_stride, output_stride, query_gradient_stride, key_value_gradient_stride, scale,
                scale * NUMKONG_F32_LOG2E_ * factor.mantissa, factor.exponent, query_tensor_scale, band, task_index,
                key_begin, key_end, rows);
            nk_stop_sme_streaming_();
        }
    }
}

/** @p values_f32x, the code values of one MX vector, times 2 to their UE8M0 @p codes_u32x less
 *  127 and @p base, exactly as @c nk_scale_f32_serial_ rounds: zero codes multiply by zero and
 *  0xFF gives NaN. */
NUMKONG_INLINE svfloat32_t nk_attention_scale_mx_f32_sme_(svfloat32_t values_f32x, svuint32_t codes_u32x,
                                                          nk_i32_t base) NUMKONG_STREAMING_ {
    svbool_t const predicate_all_b32x = svptrue_b32();
    svfloat32_t const scaled_f32x = svscale_f32_x(
        predicate_all_b32x, values_f32x,
        svsub_n_s32_x(predicate_all_b32x, svreinterpret_s32_u32(codes_u32x), 127 + base));
    svfloat32_t const zeroed_f32x = svsel_f32(svcmpeq_n_u32(predicate_all_b32x, codes_u32x, 0),
                                              svmul_n_f32_x(predicate_all_b32x, values_f32x, 0.0f), scaled_f32x);
    return svsel_f32(svcmpeq_n_u32(predicate_all_b32x, codes_u32x, 0xFF),
                     svreinterpret_f32_u32(svdup_n_u32(0x7FC00000u)), zeroed_f32x);
}

/** Stores @p stored F32 elements from element @p first of an MX row at @p destination: the BF16
 *  code values @p values_u16x, zero past @p count, times their blocks' @p scales rebased by
 *  @p base, through @c nk_attention_scale_mx_f32_sme_. */
NUMKONG_INLINE void nk_attention_store_mx_f32_sme_(svuint16_t values_u16x, nk_u8_t const *scales, nk_size_t first,
                                                   nk_size_t count, nk_size_t stored, nk_i32_t base,
                                                   nk_f32_t *destination) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw();
    svbool_t const predicate_all_b32x = svptrue_b32();
    svuint32_t const codes_u32x = svld1ub_u32(
        svwhilelt_b32_u64(first / 32, nk_size_divide_round_up_(first + count, 32)), scales + first / 32);
    for (nk_size_t half = 0; half * tile_dimension < stored; half++) {
        svuint32_t const bits_u32x = svlsl_n_u32_x(predicate_all_b32x,
                                                   half ? svunpkhi_u32(values_u16x) : svunpklo_u32(values_u16x), 16);
        svuint32_t const blocks_u32x = svlsr_n_u32_x(predicate_all_b32x,
                                                     svindex_u32((nk_u32_t)(first % 32 + half * tile_dimension), 1), 5);
        svst1_f32(
            svwhilelt_b32_u64(half * tile_dimension, stored), destination + half * tile_dimension,
            nk_attention_scale_mx_f32_sme_(svreinterpret_f32_u32(bits_u32x), svtbl_u32(codes_u32x, blocks_u32x), base));
    }
}

/** Multiplies the query gradient rows of task @p task_index by 2 to @p exponent, through
 *  @c nk_attention_backward_powers_sme_. */
NUMKONG_INLINE void nk_attention_backward_rebase_queries_sme_(void const *key_value_packed, nk_f32_t *query_gradient,
                                                              nk_size_t head_count, nk_size_t depth,
                                                              nk_u32_t const *query_offsets,
                                                              nk_size_t query_gradient_stride, nk_size_t task_index,
                                                              nk_i32_t exponent) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count,
                    segment_index = task_index / key_value_head_count;
    nk_size_t const group_values = head_count / key_value_head_count * depth;
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_f32_t high, low;
    nk_attention_backward_powers_sme_(exponent, &high, &low);
    nk_attention_backward_scale_rows_sme_(query_gradient + query_offsets[segment_index] * query_gradient_stride_floats +
                                              task_index % key_value_head_count * group_values,
                                          query_gradient_stride_floats,
                                          query_offsets[segment_index + 1] - query_offsets[segment_index], group_values,
                                          high, low);
}

/** Decodes keys @p key_begin up to @p key_end of an SME MXFP4 key and value plane pair of
 *  @p positions_padded positions into F32 rows @p depth apart, under @p key_base and
 *  @p value_base: per key tile and channel tile, the byte codes through the E2M1 table times the
 *  lanes' block scales into ZA0 rows as channels, out as positions; per value channel tile, each
 *  position pair's codes times its two scales. */
NUMKONG_INLINE void nk_attention_unpack_mxfp4_sme_(nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                   nk_size_t depth, nk_size_t positions_padded, nk_size_t key_begin,
                                                   nk_size_t key_end, nk_i32_t key_base, nk_i32_t value_base,
                                                   nk_f32_t *keys, nk_f32_t *values) NUMKONG_STREAMING_
    __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), depth_pairs = depth / 2, blocks = depth / 32;
    nk_size_t const unit_bytes = nk_attention_unit_bytes_mxfp4_sme_(depth, tile_dimension);
    nk_size_t const value_tile_bytes = positions_padded / 2 * vector_elements;
    svbool_t const predicate_all_b16x = svptrue_b16(), predicate_all_b32x = svptrue_b32();
    svuint16x2_t const table_u16x = nk_table16_u16_sme_(nk_mxfp4_table_data_sme_);
    svuint32_t const high_halves_u32x = svdup_n_u32(0xFFFF0000u);
    for (nk_size_t tile_first = key_begin - key_begin % tile_dimension; tile_first < key_end;
         tile_first += tile_dimension) {
        nk_u8_t const *tile_codes = keys_plane + tile_first / tile_dimension * tile_dimension * unit_bytes;
        nk_u8_t const *tile_scales = tile_codes + depth_pairs * vector_elements;
        nk_size_t const lane_begin = tile_first < key_begin ? key_begin - tile_first : 0;
        nk_size_t const lane_end = nk_min_of_two(tile_dimension, key_end - tile_first);
        for (nk_size_t channel_first = 0; channel_first < depth; channel_first += tile_dimension) {
            svuint32_t const codes_u32x = svld1ub_u32(predicate_all_b32x,
                                                      tile_scales + channel_first / 32 * tile_dimension);
            for (nk_size_t step = 0; step < tile_dimension / 2; step++) {
                svuint32_t const values_u32x = svreinterpret_u32_u16(svtbl2_u16(
                    table_u16x,
                    svld1ub_u16(predicate_all_b16x, tile_codes + (channel_first / 2 + step) * vector_elements)));
                svwrite_hor_za32_f32_m(0, (uint32_t)(2 * step), predicate_all_b32x,
                                       nk_attention_scale_mx_f32_sme_(
                                           svreinterpret_f32_u32(svlsl_n_u32_x(predicate_all_b32x, values_u32x, 16)),
                                           codes_u32x, key_base));
                svwrite_hor_za32_f32_m(
                    0, (uint32_t)(2 * step + 1), predicate_all_b32x,
                    nk_attention_scale_mx_f32_sme_(
                        svreinterpret_f32_u32(svand_u32_x(predicate_all_b32x, values_u32x, high_halves_u32x)),
                        codes_u32x, key_base));
            }
            for (nk_size_t lane = lane_begin; lane < lane_end; lane++)
                svst1_ver_za32(0, (uint32_t)lane, svwhilelt_b32_u64(channel_first, depth),
                               keys + (tile_first + lane - key_begin) * depth + channel_first);
        }
    }
    nk_u8_t const *pair_scales = values_plane + depth / tile_dimension * value_tile_bytes;
    for (nk_size_t channel_first = 0; channel_first < depth; channel_first += tile_dimension) {
        nk_u8_t const *tile_codes = values_plane + channel_first / tile_dimension * value_tile_bytes;
        svbool_t const channels_b32x = svwhilelt_b32_u64(channel_first, depth);
        for (nk_size_t pair = key_begin / 2; 2 * pair < key_end; pair++) {
            svuint32_t const values_u32x = svreinterpret_u32_u16(
                svtbl2_u16(table_u16x, svld1ub_u16(predicate_all_b16x, tile_codes + pair * vector_elements)));
            nk_u8_t const *codes = pair_scales + (pair * blocks + channel_first / 32) * 2;
            if (2 * pair >= key_begin)
                svst1_f32(channels_b32x, values + (2 * pair - key_begin) * depth + channel_first,
                          nk_attention_scale_mx_f32_sme_(
                              svreinterpret_f32_u32(svlsl_n_u32_x(predicate_all_b32x, values_u32x, 16)),
                              svdup_n_u32(codes[0]), value_base));
            if (2 * pair + 1 < key_end)
                svst1_f32(channels_b32x, values + (2 * pair + 1 - key_begin) * depth + channel_first,
                          nk_attention_scale_mx_f32_sme_(
                              svreinterpret_f32_u32(svand_u32_x(predicate_all_b32x, values_u32x, high_halves_u32x)),
                              svdup_n_u32(codes[1]), value_base));
        }
    }
}

/** Decodes keys @p key_begin up to @p key_end of an SME MXFP6 or MXFP8 key and value plane pair of
 *  @p positions_padded positions, BF16 elements folded under their planes' bases, into F32 rows
 *  @p depth apart: keys through the ZA0 transpose, values by position pair. A raw plane's elements
 *  stay unscaled in the pack, so they take the scale codes of its rows @p key_scales or
 *  @p value_scales here, under base zero. */
NUMKONG_INLINE void nk_attention_unpack_b16_sme_(nk_u16_t const *keys_plane, nk_u16_t const *values_plane,
                                                 nk_u8_t const *key_scales, nk_u8_t const *value_scales, int key_raw,
                                                 int value_raw, nk_size_t depth, nk_size_t positions_padded,
                                                 nk_size_t key_begin, nk_size_t key_end, nk_f32_t *keys,
                                                 nk_f32_t *values) NUMKONG_STREAMING_ __arm_inout("za") {
    nk_size_t const tile_dimension = svcntw(), vector_elements = svcnth(), blocks = depth / 32;
    svbool_t const predicate_all_b32x = svptrue_b32();
    svuint32_t const high_halves_u32x = svdup_n_u32(0xFFFF0000u);
    for (nk_size_t tile_first = key_begin - key_begin % tile_dimension; tile_first < key_end;
         tile_first += tile_dimension) {
        nk_u16_t const *tile = keys_plane + tile_first / tile_dimension * depth / 2 * vector_elements;
        nk_size_t const lane_begin = tile_first < key_begin ? key_begin - tile_first : 0;
        nk_size_t const lane_end = nk_min_of_two(tile_dimension, key_end - tile_first);
        for (nk_size_t channel_first = 0; channel_first < depth; channel_first += tile_dimension) {
            for (nk_size_t step = 0; step < tile_dimension / 2; step++) {
                svuint32_t const pairs_u32x = svld1_u32(
                    predicate_all_b32x, (nk_u32_t const *)(tile + (channel_first / 2 + step) * vector_elements));
                svwrite_hor_za32_u32_m(0, (uint32_t)(2 * step), predicate_all_b32x,
                                       svlsl_n_u32_x(predicate_all_b32x, pairs_u32x, 16));
                svwrite_hor_za32_u32_m(0, (uint32_t)(2 * step + 1), predicate_all_b32x,
                                       svand_u32_x(predicate_all_b32x, pairs_u32x, high_halves_u32x));
            }
            for (nk_size_t lane = lane_begin; lane < lane_end; lane++)
                svst1_ver_za32(0, (uint32_t)lane, svwhilelt_b32_u64(channel_first, depth),
                               keys + (tile_first + lane - key_begin) * depth + channel_first);
        }
    }
    for (nk_size_t channel_first = 0; channel_first < depth; channel_first += tile_dimension) {
        nk_u16_t const *tile = values_plane + channel_first / tile_dimension * positions_padded / 2 * vector_elements;
        svbool_t const channels_b32x = svwhilelt_b32_u64(channel_first, depth);
        for (nk_size_t pair = key_begin / 2; 2 * pair < key_end; pair++) {
            svuint32_t const pairs_u32x = svld1_u32(predicate_all_b32x,
                                                    (nk_u32_t const *)(tile + pair * vector_elements));
            if (2 * pair >= key_begin)
                svst1_u32(channels_b32x, (nk_u32_t *)values + (2 * pair - key_begin) * depth + channel_first,
                          svlsl_n_u32_x(predicate_all_b32x, pairs_u32x, 16));
            if (2 * pair + 1 < key_end)
                svst1_u32(channels_b32x, (nk_u32_t *)values + (2 * pair + 1 - key_begin) * depth + channel_first,
                          svand_u32_x(predicate_all_b32x, pairs_u32x, high_halves_u32x));
        }
    }
    for (nk_size_t position = key_begin; position < key_end && (key_raw || value_raw); position++)
        for (nk_size_t channel = 0; channel < depth; channel += tile_dimension) {
            svbool_t const channels_b32x = svwhilelt_b32_u64(channel, depth);
            nk_f32_t *key_row = keys + (position - key_begin) * depth + channel;
            nk_f32_t *value_row = values + (position - key_begin) * depth + channel;
            if (key_raw)
                svst1_f32(channels_b32x, key_row,
                          nk_attention_scale_mx_f32_sme_(svld1_f32(channels_b32x, key_row),
                                                         svdup_n_u32(key_scales[position * blocks + channel / 32]), 0));
            if (value_raw)
                svst1_f32(
                    channels_b32x, value_row,
                    nk_attention_scale_mx_f32_sme_(svld1_f32(channels_b32x, value_row),
                                                   svdup_n_u32(value_scales[position * blocks + channel / 32]), 0));
        }
}

/** Decodes an MXFP4 row of @p depth elements, its codes then its UE8M0 scale codes as serial
 *  caches and callers pass them, rebased by @p base into F32 @p destination, zero to @p padded. */
NUMKONG_INLINE void nk_attention_widen_mxfp4_sme_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                  nk_size_t padded, nk_i32_t base,
                                                  nk_f32_t *destination) NUMKONG_STREAMING_ {
    nk_size_t const vector_elements = svcnth();
    for (nk_size_t first = 0; first < padded; first += vector_elements) {
        nk_size_t const count = depth > first ? nk_min_of_two(vector_elements, depth - first) : 0;
        nk_attention_store_mx_f32_sme_(count ? nk_load_mx_e2m1_sme_(codes, first, count, 0) : svdup_n_u16(0), scales,
                                       first, count, nk_min_of_two(vector_elements, padded - first), base,
                                       destination + first);
    }
}

/** Decodes keys @p key_begin up to @p key_end of an MXFP4 key and value plane pair of serial's
 *  cached rows into F32 rows @p depth apart, under @p key_base and @p value_base. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp4_sme_(nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                       nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                       nk_i32_t key_base, nk_i32_t value_base, nk_f32_t *keys,
                                                       nk_f32_t *values) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth / 2, row_bytes = codes_bytes + depth / 32;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_row = keys_plane + position * row_bytes, *value_row = values_plane + position * row_bytes;
        nk_attention_widen_mxfp4_sme_(key_row, key_row + codes_bytes, depth, depth, key_base,
                                      keys + (position - key_begin) * depth);
        nk_attention_widen_mxfp4_sme_(value_row, value_row + codes_bytes, depth, depth, value_base,
                                      values + (position - key_begin) * depth);
    }
}

/** Decodes the MXFP4 query rows of the block from @p block_first of a task's (head, row) grid of
 *  @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token, into F32
 *  @p query_rows, each under its own plane base, stored to @p query_bases, padded to the vector. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp4_sme_(nk_mxfp4_cref_t const *queries, nk_size_t query_stride,
                                                           nk_size_t depth, nk_size_t first_token, nk_size_t first_head,
                                                           nk_size_t row_count, nk_size_t block_first,
                                                           nk_size_t grid_rows, nk_f32_t *query_rows,
                                                           nk_i32_t *query_bases) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 32,
                    query_scales_stride = query_stride * blocks / codes_bytes;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, svcntw());
    for (nk_size_t row = 0; row < 2 * svcntw() && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_widen_mxfp4_sme_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            depth_padded, query_bases[row], query_rows + row * depth_padded);
    }
}

/**
 *  @brief MXFP4 attention backward on SME in streaming mode, at every depth and vector length.
 *
 *  Per task, zeroes its gradient rows; per 512-key panel, decodes keys and values into F32 rows at
 *  @p rows under their planes' bases, from the SME tiles where @p tiled and from serial's raw rows
 *  otherwise, then per block decodes its query rows each under its own base, for the F32 block
 *  body @c nk_attention_backward_block_f32_sme_ with that base and the key base folded into the
 *  row's score multiplier and the value base into dP. The query gradients take 2 to the key base
 *  last, as @c nk_attention_backward_mxfp4_serial_ applies it.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_backward_mxfp4_sme_streaming_(
    nk_mxfp4_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, int tiled, nk_f32_t *rows) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const tile_dimension = svcntw(), block_rows = 2 * tile_dimension;
    nk_size_t const codes_bytes = depth / 2, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_size_t const unit_bytes = tiled ? nk_attention_unit_bytes_mxfp4_sme_(depth, tile_dimension) : row_bytes;
    nk_size_t const position_multiple = tiled ? 2 * tile_dimension : 1;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, position_multiple,
                                                                             unit_bytes, key_offsets, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_sme_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_sme_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_sme_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_sme_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(slot_positions, position_multiple);
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                    key_value_head_index * positions_padded * unit_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * positions_padded * unit_bytes;
        nk_i32_t const key_base = nk_attention_plane_base_serial_(
            plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index]);
        nk_i32_t const value_base = nk_attention_plane_base_serial_(
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index]);
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_task_sme_streaming_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                       head_count, depth, query_offsets, query_gradient_stride,
                                                       key_value_gradient_stride, task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_sme_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_sme_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_sme_k;
            if (tiled)
                nk_attention_unpack_mxfp4_sme_(keys_plane, values_plane, depth, positions_padded, key_begin, key_end,
                                               key_base, value_base, keys, values);
            else
                nk_attention_widen_rows_mxfp4_sme_(keys_plane, values_plane, depth, key_begin, key_end, key_base,
                                                   value_base, keys, values);
            int const finite_keys = nk_attention_backward_finite_f32_sme_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp4_sme_(queries, query_stride, depth, first_token,
                                                       key_value_head_index * head_group_size, row_count, block_first,
                                                       grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_sme_(
                    scratch, key_value_packed, keys, values, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first);
            }
        }
        nk_attention_backward_rebase_queries_sme_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                  query_gradient_stride, task_index, key_base);
    }
}

/** Decodes an MXFP6 E2M3 row of @p depth elements, its codes then its UE8M0 scale codes as serial
 *  caches and callers pass them, rebased by @p base into F32 @p destination, zero to @p padded. */
NUMKONG_INLINE void nk_attention_widen_mxfp6e2m3_sme_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                      nk_size_t padded, nk_i32_t base,
                                                      nk_f32_t *destination) NUMKONG_STREAMING_ {
    nk_size_t const vector_elements = svcnth();
    for (nk_size_t first = 0; first < padded; first += vector_elements) {
        nk_size_t const count = depth > first ? nk_min_of_two(vector_elements, depth - first) : 0;
        nk_attention_store_mx_f32_sme_(count ? nk_load_mx_e2m3_sme_(codes, first, count, 0) : svdup_n_u16(0), scales,
                                       first, count, nk_min_of_two(vector_elements, padded - first), base,
                                       destination + first);
    }
}

/** Decodes keys @p key_begin up to @p key_end of an MXFP6 E2M3 key and value plane pair of serial's
 *  cached rows into F32 rows @p depth apart, under @p key_base and @p value_base. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp6e2m3_sme_(nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                           nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                           nk_i32_t key_base, nk_i32_t value_base, nk_f32_t *keys,
                                                           nk_f32_t *values) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth, row_bytes = codes_bytes + depth / 32;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_row = keys_plane + position * row_bytes, *value_row = values_plane + position * row_bytes;
        nk_attention_widen_mxfp6e2m3_sme_(key_row, key_row + codes_bytes, depth, depth, key_base,
                                          keys + (position - key_begin) * depth);
        nk_attention_widen_mxfp6e2m3_sme_(value_row, value_row + codes_bytes, depth, depth, value_base,
                                          values + (position - key_begin) * depth);
    }
}

/** Decodes the MXFP6 E2M3 query rows of the block from @p block_first of a task's (head, row) grid
 *  of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token, into F32
 *  @p query_rows, each under its own plane base, stored to @p query_bases, padded to the vector. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp6e2m3_sme_(nk_mxfp6e2m3_cref_t const *queries,
                                                               nk_size_t query_stride, nk_size_t depth,
                                                               nk_size_t first_token, nk_size_t first_head,
                                                               nk_size_t row_count, nk_size_t block_first,
                                                               nk_size_t grid_rows, nk_f32_t *query_rows,
                                                               nk_i32_t *query_bases) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, svcntw());
    for (nk_size_t row = 0; row < 2 * svcntw() && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_widen_mxfp6e2m3_sme_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            depth_padded, query_bases[row], query_rows + row * depth_padded);
    }
}

/**
 *  @brief MXFP6 E2M3 attention backward on SME in streaming mode, at every depth and vector length.
 *
 *  Per task, zeroes its gradient rows; per 512-key panel, decodes keys and values into F32 rows at
 *  @p rows under their planes' bases, from the SME tiles of folded BF16 elements where @p tiled
 *  and from serial's raw rows otherwise, then per block decodes its query rows each under its own
 *  base, for @c nk_attention_backward_block_f32_sme_ with that base and the key base folded into
 *  the row's score multiplier and the value base into dP. The query gradients take 2 to the key
 *  base last, as @c nk_attention_backward_mxfp6e2m3_serial_ applies it.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_backward_mxfp6e2m3_sme_streaming_(
    nk_mxfp6e2m3_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, int tiled, nk_f32_t *rows) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const tile_dimension = svcntw(), block_rows = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_size_t const unit_bytes = tiled ? depth_padded * sizeof(nk_u16_t) : row_bytes;
    nk_size_t const position_multiple = tiled ? 2 * tile_dimension : 1;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, position_multiple,
                                                                             unit_bytes, key_offsets, segment_count);
    nk_size_t const scales_offset = (nk_size_t)((nk_byte_t const *)plane_exponents -
                                                (nk_byte_t const *)key_value_packed) +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_sme_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_sme_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_sme_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_sme_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(slot_positions, position_multiple);
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                    key_value_head_index * positions_padded * unit_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * positions_padded * unit_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        // nk_attention_plane_sources_serial_'s address, which streaming code cannot call
        nk_u8_t const *key_scale_rows = (nk_u8_t const *)key_value_packed + scales_offset +
                                        (2 * key_value_head_count * (key_offsets[segment_index] - key_offsets[0]) +
                                         key_value_head_index * slot_positions) *
                                            blocks;
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_task_sme_streaming_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                       head_count, depth, query_offsets, query_gradient_stride,
                                                       key_value_gradient_stride, task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_sme_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_sme_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_sme_k;
            if (tiled)
                nk_attention_unpack_b16_sme_(
                    (nk_u16_t const *)keys_plane, (nk_u16_t const *)values_plane, key_scale_rows,
                    key_scale_rows + key_value_head_count * slot_positions * blocks,
                    key_exponent == nk_attention_raw_plane_k, value_exponent == nk_attention_raw_plane_k, depth,
                    positions_padded, key_begin, key_end, keys, values);
            else
                nk_attention_widen_rows_mxfp6e2m3_sme_(keys_plane, values_plane, depth, key_begin, key_end, key_base,
                                                       value_base, keys, values);
            int const finite_keys = nk_attention_backward_finite_f32_sme_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp6e2m3_sme_(queries, query_stride, depth, first_token,
                                                           key_value_head_index * head_group_size, row_count,
                                                           block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_sme_(
                    scratch, key_value_packed, keys, values, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first);
            }
        }
        nk_attention_backward_rebase_queries_sme_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                  query_gradient_stride, task_index, key_base);
    }
}

/** Decodes an MXFP6 E3M2 row of @p depth elements, its codes then its UE8M0 scale codes as serial
 *  caches and callers pass them, rebased by @p base into F32 @p destination, zero to @p padded. */
NUMKONG_INLINE void nk_attention_widen_mxfp6e3m2_sme_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                      nk_size_t padded, nk_i32_t base,
                                                      nk_f32_t *destination) NUMKONG_STREAMING_ {
    nk_size_t const vector_elements = svcnth();
    for (nk_size_t first = 0; first < padded; first += vector_elements) {
        nk_size_t const count = depth > first ? nk_min_of_two(vector_elements, depth - first) : 0;
        nk_attention_store_mx_f32_sme_(count ? nk_load_mx_e3m2_sme_(codes, first, count, 0) : svdup_n_u16(0), scales,
                                       first, count, nk_min_of_two(vector_elements, padded - first), base,
                                       destination + first);
    }
}

/** Decodes keys @p key_begin up to @p key_end of an MXFP6 E3M2 key and value plane pair of serial's
 *  cached rows into F32 rows @p depth apart, under @p key_base and @p value_base. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp6e3m2_sme_(nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                           nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                           nk_i32_t key_base, nk_i32_t value_base, nk_f32_t *keys,
                                                           nk_f32_t *values) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth, row_bytes = codes_bytes + depth / 32;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_row = keys_plane + position * row_bytes, *value_row = values_plane + position * row_bytes;
        nk_attention_widen_mxfp6e3m2_sme_(key_row, key_row + codes_bytes, depth, depth, key_base,
                                          keys + (position - key_begin) * depth);
        nk_attention_widen_mxfp6e3m2_sme_(value_row, value_row + codes_bytes, depth, depth, value_base,
                                          values + (position - key_begin) * depth);
    }
}

/** Decodes the MXFP6 E3M2 query rows of the block from @p block_first of a task's (head, row) grid
 *  of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token, into F32
 *  @p query_rows, each under its own plane base, stored to @p query_bases, padded to the vector. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp6e3m2_sme_(nk_mxfp6e3m2_cref_t const *queries,
                                                               nk_size_t query_stride, nk_size_t depth,
                                                               nk_size_t first_token, nk_size_t first_head,
                                                               nk_size_t row_count, nk_size_t block_first,
                                                               nk_size_t grid_rows, nk_f32_t *query_rows,
                                                               nk_i32_t *query_bases) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, svcntw());
    for (nk_size_t row = 0; row < 2 * svcntw() && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_widen_mxfp6e3m2_sme_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            depth_padded, query_bases[row], query_rows + row * depth_padded);
    }
}

/**
 *  @brief MXFP6 E3M2 attention backward on SME in streaming mode, at every depth and vector length.
 *
 *  Per task, zeroes its gradient rows; per 512-key panel, decodes keys and values into F32 rows at
 *  @p rows under their planes' bases, from the SME tiles of folded BF16 elements where @p tiled
 *  and from serial's raw rows otherwise, then per block decodes its query rows each under its own
 *  base, for @c nk_attention_backward_block_f32_sme_ with that base and the key base folded into
 *  the row's score multiplier and the value base into dP. The query gradients take 2 to the key
 *  base last, as @c nk_attention_backward_mxfp6e3m2_serial_ applies it.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_backward_mxfp6e3m2_sme_streaming_(
    nk_mxfp6e3m2_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, int tiled, nk_f32_t *rows) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const tile_dimension = svcntw(), block_rows = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_size_t const unit_bytes = tiled ? depth_padded * sizeof(nk_u16_t) : row_bytes;
    nk_size_t const position_multiple = tiled ? 2 * tile_dimension : 1;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, position_multiple,
                                                                             unit_bytes, key_offsets, segment_count);
    nk_size_t const scales_offset = (nk_size_t)((nk_byte_t const *)plane_exponents -
                                                (nk_byte_t const *)key_value_packed) +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_sme_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_sme_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_sme_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_sme_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(slot_positions, position_multiple);
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                    key_value_head_index * positions_padded * unit_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * positions_padded * unit_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        // nk_attention_plane_sources_serial_'s address, which streaming code cannot call
        nk_u8_t const *key_scale_rows = (nk_u8_t const *)key_value_packed + scales_offset +
                                        (2 * key_value_head_count * (key_offsets[segment_index] - key_offsets[0]) +
                                         key_value_head_index * slot_positions) *
                                            blocks;
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_task_sme_streaming_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                       head_count, depth, query_offsets, query_gradient_stride,
                                                       key_value_gradient_stride, task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_sme_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_sme_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_sme_k;
            if (tiled)
                nk_attention_unpack_b16_sme_(
                    (nk_u16_t const *)keys_plane, (nk_u16_t const *)values_plane, key_scale_rows,
                    key_scale_rows + key_value_head_count * slot_positions * blocks,
                    key_exponent == nk_attention_raw_plane_k, value_exponent == nk_attention_raw_plane_k, depth,
                    positions_padded, key_begin, key_end, keys, values);
            else
                nk_attention_widen_rows_mxfp6e3m2_sme_(keys_plane, values_plane, depth, key_begin, key_end, key_base,
                                                       value_base, keys, values);
            int const finite_keys = nk_attention_backward_finite_f32_sme_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp6e3m2_sme_(queries, query_stride, depth, first_token,
                                                           key_value_head_index * head_group_size, row_count,
                                                           block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_sme_(
                    scratch, key_value_packed, keys, values, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first);
            }
        }
        nk_attention_backward_rebase_queries_sme_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                  query_gradient_stride, task_index, key_base);
    }
}

/** Decodes an MXFP8 E4M3 row of @p depth elements, its codes then its UE8M0 scale codes as serial
 *  caches and callers pass them, rebased by @p base into F32 @p destination, zero to @p padded. */
NUMKONG_INLINE void nk_attention_widen_mxfp8e4m3_sme_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                      nk_size_t padded, nk_i32_t base,
                                                      nk_f32_t *destination) NUMKONG_STREAMING_ {
    nk_size_t const vector_elements = svcnth();
    for (nk_size_t first = 0; first < padded; first += vector_elements) {
        nk_size_t const count = depth > first ? nk_min_of_two(vector_elements, depth - first) : 0;
        nk_attention_store_mx_f32_sme_(count ? nk_load_mx_e4m3_sme_(codes, first, count, 0) : svdup_n_u16(0), scales,
                                       first, count, nk_min_of_two(vector_elements, padded - first), base,
                                       destination + first);
    }
}

/** Decodes keys @p key_begin up to @p key_end of an MXFP8 E4M3 key and value plane pair of serial's
 *  cached rows into F32 rows @p depth apart, under @p key_base and @p value_base. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp8e4m3_sme_(nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                           nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                           nk_i32_t key_base, nk_i32_t value_base, nk_f32_t *keys,
                                                           nk_f32_t *values) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth, row_bytes = codes_bytes + depth / 32;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_row = keys_plane + position * row_bytes, *value_row = values_plane + position * row_bytes;
        nk_attention_widen_mxfp8e4m3_sme_(key_row, key_row + codes_bytes, depth, depth, key_base,
                                          keys + (position - key_begin) * depth);
        nk_attention_widen_mxfp8e4m3_sme_(value_row, value_row + codes_bytes, depth, depth, value_base,
                                          values + (position - key_begin) * depth);
    }
}

/** Decodes the MXFP8 E4M3 query rows of the block from @p block_first of a task's (head, row) grid
 *  of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token, into F32
 *  @p query_rows, each under its own plane base, stored to @p query_bases, padded to the vector. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp8e4m3_sme_(nk_mxfp8e4m3_cref_t const *queries,
                                                               nk_size_t query_stride, nk_size_t depth,
                                                               nk_size_t first_token, nk_size_t first_head,
                                                               nk_size_t row_count, nk_size_t block_first,
                                                               nk_size_t grid_rows, nk_f32_t *query_rows,
                                                               nk_i32_t *query_bases) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, svcntw());
    for (nk_size_t row = 0; row < 2 * svcntw() && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_widen_mxfp8e4m3_sme_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            depth_padded, query_bases[row], query_rows + row * depth_padded);
    }
}

/**
 *  @brief MXFP8 E4M3 attention backward on SME in streaming mode, at every depth and vector length.
 *
 *  Per task, zeroes its gradient rows; per 512-key panel, decodes keys and values into F32 rows at
 *  @p rows under their planes' bases, from the SME tiles of folded BF16 elements where @p tiled
 *  and from serial's raw rows otherwise, then per block decodes its query rows each under its own
 *  base, for @c nk_attention_backward_block_f32_sme_ with that base and the key base folded into
 *  the row's score multiplier and the value base into dP. The query gradients take 2 to the key
 *  base last, as @c nk_attention_backward_mxfp8e4m3_serial_ applies it.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_backward_mxfp8e4m3_sme_streaming_(
    nk_mxfp8e4m3_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, int tiled, nk_f32_t *rows) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const tile_dimension = svcntw(), block_rows = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_size_t const unit_bytes = tiled ? depth_padded * sizeof(nk_u16_t) : row_bytes;
    nk_size_t const position_multiple = tiled ? 2 * tile_dimension : 1;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, position_multiple,
                                                                             unit_bytes, key_offsets, segment_count);
    nk_size_t const scales_offset = (nk_size_t)((nk_byte_t const *)plane_exponents -
                                                (nk_byte_t const *)key_value_packed) +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_sme_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_sme_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_sme_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_sme_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(slot_positions, position_multiple);
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                    key_value_head_index * positions_padded * unit_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * positions_padded * unit_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        // nk_attention_plane_sources_serial_'s address, which streaming code cannot call
        nk_u8_t const *key_scale_rows = (nk_u8_t const *)key_value_packed + scales_offset +
                                        (2 * key_value_head_count * (key_offsets[segment_index] - key_offsets[0]) +
                                         key_value_head_index * slot_positions) *
                                            blocks;
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_task_sme_streaming_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                       head_count, depth, query_offsets, query_gradient_stride,
                                                       key_value_gradient_stride, task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_sme_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_sme_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_sme_k;
            if (tiled)
                nk_attention_unpack_b16_sme_(
                    (nk_u16_t const *)keys_plane, (nk_u16_t const *)values_plane, key_scale_rows,
                    key_scale_rows + key_value_head_count * slot_positions * blocks,
                    key_exponent == nk_attention_raw_plane_k, value_exponent == nk_attention_raw_plane_k, depth,
                    positions_padded, key_begin, key_end, keys, values);
            else
                nk_attention_widen_rows_mxfp8e4m3_sme_(keys_plane, values_plane, depth, key_begin, key_end, key_base,
                                                       value_base, keys, values);
            int const finite_keys = nk_attention_backward_finite_f32_sme_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp8e4m3_sme_(queries, query_stride, depth, first_token,
                                                           key_value_head_index * head_group_size, row_count,
                                                           block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_sme_(
                    scratch, key_value_packed, keys, values, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first);
            }
        }
        nk_attention_backward_rebase_queries_sme_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                  query_gradient_stride, task_index, key_base);
    }
}

/** Decodes an MXFP8 E5M2 row of @p depth elements, its codes then its UE8M0 scale codes as serial
 *  caches and callers pass them, rebased by @p base into F32 @p destination, zero to @p padded. */
NUMKONG_INLINE void nk_attention_widen_mxfp8e5m2_sme_(nk_u8_t const *codes, nk_u8_t const *scales, nk_size_t depth,
                                                      nk_size_t padded, nk_i32_t base,
                                                      nk_f32_t *destination) NUMKONG_STREAMING_ {
    nk_size_t const vector_elements = svcnth();
    for (nk_size_t first = 0; first < padded; first += vector_elements) {
        nk_size_t const count = depth > first ? nk_min_of_two(vector_elements, depth - first) : 0;
        nk_attention_store_mx_f32_sme_(count ? nk_load_mx_e5m2_sme_(codes, first, count, 0) : svdup_n_u16(0), scales,
                                       first, count, nk_min_of_two(vector_elements, padded - first), base,
                                       destination + first);
    }
}

/** Decodes keys @p key_begin up to @p key_end of an MXFP8 E5M2 key and value plane pair of serial's
 *  cached rows into F32 rows @p depth apart, under @p key_base and @p value_base. */
NUMKONG_INLINE void nk_attention_widen_rows_mxfp8e5m2_sme_(nk_u8_t const *keys_plane, nk_u8_t const *values_plane,
                                                           nk_size_t depth, nk_size_t key_begin, nk_size_t key_end,
                                                           nk_i32_t key_base, nk_i32_t value_base, nk_f32_t *keys,
                                                           nk_f32_t *values) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth, row_bytes = codes_bytes + depth / 32;
    for (nk_size_t position = key_begin; position < key_end; position++) {
        nk_u8_t const *key_row = keys_plane + position * row_bytes, *value_row = values_plane + position * row_bytes;
        nk_attention_widen_mxfp8e5m2_sme_(key_row, key_row + codes_bytes, depth, depth, key_base,
                                          keys + (position - key_begin) * depth);
        nk_attention_widen_mxfp8e5m2_sme_(value_row, value_row + codes_bytes, depth, depth, value_base,
                                          values + (position - key_begin) * depth);
    }
}

/** Decodes the MXFP8 E5M2 query rows of the block from @p block_first of a task's (head, row) grid
 *  of @p grid_rows, @p row_count rows per head from @p first_head at token @p first_token, into F32
 *  @p query_rows, each under its own plane base, stored to @p query_bases, padded to the vector. */
NUMKONG_INLINE void nk_attention_backward_stage_mxfp8e5m2_sme_(nk_mxfp8e5m2_cref_t const *queries,
                                                               nk_size_t query_stride, nk_size_t depth,
                                                               nk_size_t first_token, nk_size_t first_head,
                                                               nk_size_t row_count, nk_size_t block_first,
                                                               nk_size_t grid_rows, nk_f32_t *query_rows,
                                                               nk_i32_t *query_bases) NUMKONG_STREAMING_ {
    nk_size_t const codes_bytes = depth, blocks = depth / 32, query_scales_stride = query_stride * blocks / codes_bytes;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, svcntw());
    for (nk_size_t row = 0; row < 2 * svcntw() && block_first + row < grid_rows; row++) {
        nk_size_t const flat = block_first + row, token = first_token + flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count;
        nk_u8_t const *row_scales = (nk_u8_t const *)queries->scales + token * query_scales_stride +
                                    head_index * blocks;
        query_bases[row] = nk_attention_plane_base_serial_(
            nk_attention_plane_exponent_ue8m0_(row_scales, blocks, 1, blocks));
        nk_attention_widen_mxfp8e5m2_sme_(
            (nk_u8_t const *)queries->elements + token * query_stride + head_index * codes_bytes, row_scales, depth,
            depth_padded, query_bases[row], query_rows + row * depth_padded);
    }
}

/**
 *  @brief MXFP8 E5M2 attention backward on SME in streaming mode, at every depth and vector length.
 *
 *  Per task, zeroes its gradient rows; per 512-key panel, decodes keys and values into F32 rows at
 *  @p rows under their planes' bases, from the SME tiles of folded BF16 elements where @p tiled
 *  and from serial's raw rows otherwise, then per block decodes its query rows each under its own
 *  base, for @c nk_attention_backward_block_f32_sme_ with that base and the key base folded into
 *  the row's score multiplier and the value base into dP. The query gradients take 2 to the key
 *  base last, as @c nk_attention_backward_mxfp8e5m2_serial_ applies it.
 */
__arm_new("za") NUMKONG_OUTLINED void nk_attention_backward_mxfp8e5m2_sme_streaming_(
    nk_mxfp8e5m2_cref_t const *queries, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_f32_t *key_gradient,
    nk_f32_t *value_gradient, nk_size_t head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t query_gradient_stride,
    nk_size_t key_value_gradient_stride, nk_f32_t scale, nk_diagonal_band_t band, nk_size_t tasks_begin,
    nk_size_t tasks_end, int tiled, nk_f32_t *rows) NUMKONG_STREAMING_ {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_u64_t const *payload_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    nk_u8_t const *payload_base = (nk_u8_t const *)key_value_packed + sizeof(*header) +
                                  nk_attention_pack_directory_size_(segment_count);
    nk_size_t const tile_dimension = svcntw(), block_rows = 2 * tile_dimension;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = codes_bytes + blocks;
    nk_size_t const unit_bytes = tiled ? depth_padded * sizeof(nk_u16_t) : row_bytes;
    nk_size_t const position_multiple = tiled ? 2 * tile_dimension : 1;
    nk_i8_t const *plane_exponents = (nk_i8_t const *)key_value_packed + nk_attention_plane_exponents_offset_serial_(
                                                                             key_value_head_count, position_multiple,
                                                                             unit_bytes, key_offsets, segment_count);
    nk_size_t const scales_offset = (nk_size_t)((nk_byte_t const *)plane_exponents -
                                                (nk_byte_t const *)key_value_packed) +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t *keys = rows, *values = rows + nk_attention_panel_sme_k * depth;
    nk_f32_t *scratch = values + nk_attention_panel_sme_k * depth;
    nk_f32_t *query_rows = nk_attention_backward_query_rows_sme_(scratch, depth);
    nk_i32_t query_bases[nk_attention_backward_rows_sme_k];
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(slot_positions, position_multiple);
        nk_u8_t const *keys_plane = payload_base + payload_offsets[segment_index] +
                                    key_value_head_index * positions_padded * unit_bytes;
        nk_u8_t const *values_plane = keys_plane + key_value_head_count * positions_padded * unit_bytes;
        nk_i8_t const key_exponent = plane_exponents[2 * segment_index * key_value_head_count + key_value_head_index];
        nk_i8_t const value_exponent =
            plane_exponents[(2 * segment_index + 1) * key_value_head_count + key_value_head_index];
        nk_i32_t const key_base = nk_attention_plane_base_serial_(key_exponent),
                       value_base = nk_attention_plane_base_serial_(value_exponent);
        // nk_attention_plane_sources_serial_'s address, which streaming code cannot call
        nk_u8_t const *key_scale_rows = (nk_u8_t const *)key_value_packed + scales_offset +
                                        (2 * key_value_head_count * (key_offsets[segment_index] - key_offsets[0]) +
                                         key_value_head_index * slot_positions) *
                                            blocks;
        nk_size_t const first_token = query_offsets[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - first_token,
                        grid_rows = head_group_size * row_count;
        nk_attention_backward_zero_task_sme_streaming_(key_value_packed, query_gradient, key_gradient, value_gradient,
                                                       head_count, depth, query_offsets, query_gradient_stride,
                                                       key_value_gradient_stride, task_index);
        for (nk_size_t key_begin = 0; key_begin < key_lengths[segment_index]; key_begin += nk_attention_panel_sme_k) {
            nk_size_t const key_end = key_lengths[segment_index] - key_begin < nk_attention_panel_sme_k
                                          ? key_lengths[segment_index]
                                          : key_begin + nk_attention_panel_sme_k;
            if (tiled)
                nk_attention_unpack_b16_sme_(
                    (nk_u16_t const *)keys_plane, (nk_u16_t const *)values_plane, key_scale_rows,
                    key_scale_rows + key_value_head_count * slot_positions * blocks,
                    key_exponent == nk_attention_raw_plane_k, value_exponent == nk_attention_raw_plane_k, depth,
                    positions_padded, key_begin, key_end, keys, values);
            else
                nk_attention_widen_rows_mxfp8e5m2_sme_(keys_plane, values_plane, depth, key_begin, key_end, key_base,
                                                       value_base, keys, values);
            int const finite_keys = nk_attention_backward_finite_f32_sme_(keys, (key_end - key_begin) * depth);
            for (nk_size_t block_first = 0; block_first < grid_rows; block_first += block_rows) {
                nk_attention_backward_stage_mxfp8e5m2_sme_(queries, query_stride, depth, first_token,
                                                           key_value_head_index * head_group_size, row_count,
                                                           block_first, grid_rows, query_rows, query_bases);
                nk_attention_backward_block_f32_sme_(
                    scratch, key_value_packed, keys, values, finite_keys, output, output_gradient, log_sum_exp,
                    query_gradient, key_gradient, value_gradient, head_count, depth, query_offsets, output_stride,
                    query_gradient_stride, key_value_gradient_stride, scale, scale * NUMKONG_F32_LOG2E_, key_base,
                    query_bases, value_base, band, task_index, key_begin, key_end, block_first);
            }
        }
        nk_attention_backward_rebase_queries_sme_(key_value_packed, query_gradient, head_count, depth, query_offsets,
                                                  query_gradient_stride, task_index, key_base);
    }
}

#if NUMKONG_TARGET_SME
#if NUMKONG_FAMILY_ATTENTION

/** Appends rows to an SME BF16 pack through the pack's tile layouts, one position tile at a time,
 *  storing only the new positions' lanes. */
NUMKONG_INLINE void nk_attention_append_bf16_sme_(nk_bf16_t const *keys, nk_bf16_t const *values,
                                                  nk_u32_t const *append_counts, nk_size_t key_stride,
                                                  nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                  nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements, depth_padded * sizeof(nk_u16_t), &row_segment,
            &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        // One position tile at a time, so each K store covers a single tile
        for (nk_size_t position_begin = task.length, position_end; position_begin < end;
             position_begin = position_end) {
            position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
            nk_size_t const source = task.first_row + position_begin - task.length,
                            rows = position_end - position_begin;
            nk_start_sme_streaming_();
            nk_attention_write_keys_b16_sme_streaming_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                key_stride, position_begin, position_end, depth, depth_padded, (nk_u16_t *)task.keys_plane);
            nk_attention_write_values_b16_sme_streaming_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                value_stride, position_begin, position_end, depth, depth_padded, positions_padded,
                (nk_u16_t *)task.values_plane);
            nk_stop_sme_streaming_();
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_sme_ for E4M3, each tile's rows widened to BF16 as the pack does. */
NUMKONG_INLINE void nk_attention_append_e4m3_sme_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                  nk_u32_t const *append_counts, nk_size_t key_stride,
                                                  nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                  nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_align_(64) nk_u16_t staged[nk_attention_max_tile_sme_k * nk_attention_max_depth_sme_k];
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements, depth_padded * sizeof(nk_u16_t), &row_segment,
            &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        // One position tile at a time, so each K store covers a single tile
        for (nk_size_t position_begin = task.length, position_end; position_begin < end;
             position_begin = position_end) {
            position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
            nk_size_t const source = task.first_row + position_begin - task.length,
                            rows = position_end - position_begin;
            nk_start_sme_streaming_();
            nk_attention_stage_rows_e4m3_sme_streaming_(
                (nk_u8_t const *)keys + source * key_stride + task.key_value_head * depth, key_stride, rows, depth,
                depth_padded, staged);
            nk_attention_write_keys_b16_sme_streaming_((nk_byte_t const *)staged, depth_padded * sizeof(nk_u16_t),
                                                       position_begin, position_end, depth, depth_padded,
                                                       (nk_u16_t *)task.keys_plane);
            nk_attention_stage_rows_e4m3_sme_streaming_(
                (nk_u8_t const *)values + source * value_stride + task.key_value_head * depth, value_stride, rows,
                depth, depth_padded, staged);
            nk_attention_write_values_b16_sme_streaming_((nk_byte_t const *)staged, depth_padded * sizeof(nk_u16_t),
                                                         position_begin, position_end, depth, depth_padded,
                                                         positions_padded, (nk_u16_t *)task.values_plane);
            nk_stop_sme_streaming_();
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_sme_ for F16. */
NUMKONG_INLINE void nk_attention_append_f16_sme_(nk_f16_t const *keys, nk_f16_t const *values,
                                                 nk_u32_t const *append_counts, nk_size_t key_stride,
                                                 nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                 nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements, depth_padded * sizeof(nk_u16_t), &row_segment,
            &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        // One position tile at a time, so each K store covers a single tile
        for (nk_size_t position_begin = task.length, position_end; position_begin < end;
             position_begin = position_end) {
            position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
            nk_size_t const source = task.first_row + position_begin - task.length,
                            rows = position_end - position_begin;
            nk_start_sme_streaming_();
            nk_attention_write_keys_b16_sme_streaming_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_f16_t),
                key_stride, position_begin, position_end, depth, depth_padded, (nk_u16_t *)task.keys_plane);
            nk_attention_write_values_b16_sme_streaming_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_f16_t),
                value_stride, position_begin, position_end, depth, depth_padded, positions_padded,
                (nk_u16_t *)task.values_plane);
            nk_stop_sme_streaming_();
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** @c nk_attention_append_bf16_sme_ for NVFP4: rows keep their byte codes and UE4M3 block scales,
 *  as the pack writes them, a position tile at a time. */
NUMKONG_INLINE void nk_attention_append_nvfp4_sme_(nk_nvfp4_cref_t const *keys, nk_nvfp4_cref_t const *values,
                                                   nk_u32_t const *append_counts, nk_size_t key_stride,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const key_scales_stride = key_stride / 8, value_scales_stride = value_stride / 8;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements,
            nk_attention_unit_bytes_nvfp4_sme_(depth, tile_dimension), &row_segment, &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        nk_u8_t const *key_codes = (nk_u8_t const *)keys->elements + task.first_row * key_stride +
                                   task.key_value_head * depth / 2;
        nk_u8_t const *key_scales = (nk_u8_t const *)keys->scales + task.first_row * key_scales_stride +
                                    task.key_value_head * depth / 16;
        nk_u8_t const *value_codes = (nk_u8_t const *)values->elements + task.first_row * value_stride +
                                     task.key_value_head * depth / 2;
        nk_u8_t const *value_scales = (nk_u8_t const *)values->scales + task.first_row * value_scales_stride +
                                      task.key_value_head * depth / 16;
        if (task.rows != 0) {
            nk_start_sme_streaming_();
            // One position tile at a time, so each key store covers a single tile
            for (nk_size_t position_begin = task.length, position_end; position_begin < end;
                 position_begin = position_end) {
                position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
                nk_size_t const source = position_begin - task.length;
                nk_attention_write_keys_nvfp4_sme_streaming_(
                    key_codes + source * key_stride, key_stride, key_scales + source * key_scales_stride,
                    key_scales_stride, position_begin, position_end, depth, (nk_u8_t *)task.keys_plane);
            }
            nk_attention_write_values_nvfp4_sme_streaming_(value_codes, value_stride, value_scales, value_scales_stride,
                                                           task.length, end, depth, positions_padded,
                                                           (nk_u8_t *)task.values_plane);
            nk_stop_sme_streaming_();
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** MXFP4 append core: new rows' byte codes and scale codes into each plane a position tile at a
 *  time, as the pack writes them, then each plane's exponent entry over all its positions. */
NUMKONG_INLINE void nk_attention_append_mxfp4_sme_(nk_mxfp4_cref_t const *keys, nk_mxfp4_cref_t const *values,
                                                   nk_u32_t const *append_counts, nk_size_t key_stride,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count, blocks = depth / 32;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const unit_bytes = nk_attention_unit_bytes_mxfp4_sme_(depth, tile_dimension);
    nk_size_t const key_scales_stride = key_stride / 16, value_scales_stride = value_stride / 16;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed +
                               nk_attention_plane_exponents_offset_serial_(key_value_head_count, vector_elements,
                                                                           unit_bytes, key_offsets, segment_count);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements, unit_bytes, &row_segment, &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        nk_u8_t const *key_codes = (nk_u8_t const *)keys->elements + task.first_row * key_stride +
                                   task.key_value_head * depth / 2;
        nk_u8_t const *key_scales = (nk_u8_t const *)keys->scales + task.first_row * key_scales_stride +
                                    task.key_value_head * blocks;
        nk_u8_t const *value_codes = (nk_u8_t const *)values->elements + task.first_row * value_stride +
                                     task.key_value_head * depth / 2;
        nk_u8_t const *value_scales = (nk_u8_t const *)values->scales + task.first_row * value_scales_stride +
                                      task.key_value_head * blocks;
        nk_start_sme_streaming_();
        // One position tile at a time, so each key store covers a single tile
        for (nk_size_t position_begin = task.length, position_end; position_begin < end;
             position_begin = position_end) {
            position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
            nk_size_t const source = position_begin - task.length;
            nk_attention_write_keys_mxfp4_sme_streaming_(
                key_codes + source * key_stride, key_stride, key_scales + source * key_scales_stride, key_scales_stride,
                position_begin, position_end, depth, (nk_u8_t *)task.keys_plane);
        }
        nk_attention_write_values_mxfp4_sme_streaming_(value_codes, value_stride, value_scales, value_scales_stride,
                                                       task.length, end, depth, positions_padded,
                                                       (nk_u8_t *)task.values_plane);
        nk_stop_sme_streaming_();
        plane_exponents[2 * task.segment * key_value_head_count + task.key_value_head] =
            nk_attention_plane_entry_mxfp4_sme_((nk_u8_t const *)task.keys_plane, 1, tile_dimension, depth,
                                                positions_padded, end);
        plane_exponents[(2 * task.segment + 1) * key_value_head_count + task.key_value_head] =
            nk_attention_plane_entry_mxfp4_sme_((nk_u8_t const *)task.values_plane, 0, tile_dimension, depth,
                                                positions_padded, end);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Stages @p rows MXFP6 E2M3 rows of codes and scale codes, @p codes_stride and @p scales_stride
 *  bytes apart, as bf16 under @p base into @p staged rows of @p depth_padded lanes. */
NUMKONG_OUTLINED void nk_attention_stage_rows_mxfp6e2m3_sme_streaming_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                                       nk_u8_t const *scales, nk_size_t scales_stride,
                                                                       nk_size_t rows, nk_size_t depth,
                                                                       nk_size_t depth_padded, nk_i32_t base,
                                                                       nk_u16_t *staged) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw();
    for (nk_size_t row_index = 0; row_index < rows; row_index++)
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index += tile_dimension) {
            nk_size_t const channels = nk_min_of_two(tile_dimension, depth - channel_index);
            svst1_u16(svwhilelt_b16_u64(0u, channels), staged + row_index * depth_padded + channel_index,
                      nk_decode_row_mxfp6e2m3_sme_(codes + row_index * codes_stride, scales + row_index * scales_stride,
                                                   channel_index, channels, base));
        }
}

/** Writes positions @p begin up to @p end of an MXFP6 E2M3 plane from appended rows of
 *  @p codes and @p scales, @p codes_stride and @p scales_stride bytes apart, a position tile
 *  at a time through @p staged into the key or value tile layout, under the fold base of the
 *  plane's entry @p exponent. */
NUMKONG_INLINE void nk_attention_write_plane_mxfp6e2m3_sme_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                            nk_u8_t const *scales, nk_size_t scales_stride,
                                                            nk_i8_t exponent, nk_size_t begin, nk_size_t end,
                                                            nk_size_t depth, nk_size_t depth_padded,
                                                            nk_size_t positions_padded, int keys, nk_byte_t *plane,
                                                            nk_u16_t *staged) {
    nk_size_t const tile_dimension = nk_cntw_sme_(), row_bytes = depth_padded * sizeof(nk_u16_t);
    for (nk_size_t position_begin = begin, position_end; position_begin < end; position_begin = position_end) {
        position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
        nk_start_sme_streaming_();
        nk_attention_stage_rows_mxfp6e2m3_sme_streaming_(codes + (position_begin - begin) * codes_stride, codes_stride,
                                                         scales + (position_begin - begin) * scales_stride,
                                                         scales_stride, position_end - position_begin, depth,
                                                         depth_padded, nk_attention_fold_base_sme_(exponent), staged);
        if (keys)
            nk_attention_write_keys_b16_sme_streaming_((nk_byte_t const *)staged, row_bytes, position_begin,
                                                       position_end, depth, depth_padded, (nk_u16_t *)plane);
        else
            nk_attention_write_values_b16_sme_streaming_((nk_byte_t const *)staged, row_bytes, position_begin,
                                                         position_end, depth, depth_padded, positions_padded,
                                                         (nk_u16_t *)plane);
        nk_stop_sme_streaming_();
    }
}

/** MXFP6 E2M3 append core: new rows' scale codes into each plane's scale rows, the plane refolded
 *  in place when its exponent entry moves, then the new rows through the pack's tile layouts. */
NUMKONG_INLINE void nk_attention_append_mxfp6e2m3_sme_(nk_mxfp6e2m3_cref_t const *keys,
                                                       nk_mxfp6e2m3_cref_t const *values, nk_u32_t const *append_counts,
                                                       nk_size_t key_stride, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_u16_t), codes_bytes = depth, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(
        key_value_head_count, vector_elements, row_bytes, key_offsets, segment_count);
    nk_size_t const scales_offset = exponents_offset +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    nk_align_(64) nk_u16_t staged[nk_attention_max_tile_sme_k * nk_attention_max_depth_sme_k];
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements, row_bytes, &row_segment, &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e2m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const scales_stride = stride * blocks / codes_bytes;
            nk_byte_t *plane = plane_index < key_value_head_count ? task.keys_plane : task.values_plane;
            nk_u8_t const *codes = (nk_u8_t const *)operand->elements + task.first_row * stride +
                                   task.key_value_head * codes_bytes;
            nk_u8_t const *scales = (nk_u8_t const *)operand->scales + task.first_row * scales_stride +
                                    task.key_value_head * blocks;
            nk_u8_t *scale_rows = nk_attention_plane_sources_serial_(key_value_packed, scales_offset,
                                                                     key_value_head_count, key_offsets, task.segment,
                                                                     plane_index, 0, blocks);
            nk_attention_copy_scale_rows_sme_streaming_(scales, scales_stride, task.rows, blocks,
                                                        scale_rows + task.length * blocks);
            nk_i8_t const exponent = nk_attention_plane_exponent_ue8m0_(scale_rows, blocks, end, blocks);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            if (exponent != *entry)
                nk_attention_refold_plane_sme_((nk_u16_t *)plane, scale_rows, *entry, exponent, task.length, depth,
                                               positions_padded, plane_index < key_value_head_count);
            nk_attention_write_plane_mxfp6e2m3_sme_(codes, stride, scales, scales_stride, exponent, task.length, end,
                                                    depth, depth_padded, positions_padded,
                                                    plane_index < key_value_head_count, plane, staged);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Stages @p rows MXFP6 E3M2 rows of codes and scale codes, @p codes_stride and @p scales_stride
 *  bytes apart, as bf16 under @p base into @p staged rows of @p depth_padded lanes. */
NUMKONG_OUTLINED void nk_attention_stage_rows_mxfp6e3m2_sme_streaming_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                                       nk_u8_t const *scales, nk_size_t scales_stride,
                                                                       nk_size_t rows, nk_size_t depth,
                                                                       nk_size_t depth_padded, nk_i32_t base,
                                                                       nk_u16_t *staged) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw();
    for (nk_size_t row_index = 0; row_index < rows; row_index++)
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index += tile_dimension) {
            nk_size_t const channels = nk_min_of_two(tile_dimension, depth - channel_index);
            svst1_u16(svwhilelt_b16_u64(0u, channels), staged + row_index * depth_padded + channel_index,
                      nk_decode_row_mxfp6e3m2_sme_(codes + row_index * codes_stride, scales + row_index * scales_stride,
                                                   channel_index, channels, base));
        }
}

/** Writes positions @p begin up to @p end of an MXFP6 E3M2 plane from appended rows of
 *  @p codes and @p scales, @p codes_stride and @p scales_stride bytes apart, a position tile
 *  at a time through @p staged into the key or value tile layout, under the fold base of the
 *  plane's entry @p exponent. */
NUMKONG_INLINE void nk_attention_write_plane_mxfp6e3m2_sme_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                            nk_u8_t const *scales, nk_size_t scales_stride,
                                                            nk_i8_t exponent, nk_size_t begin, nk_size_t end,
                                                            nk_size_t depth, nk_size_t depth_padded,
                                                            nk_size_t positions_padded, int keys, nk_byte_t *plane,
                                                            nk_u16_t *staged) {
    nk_size_t const tile_dimension = nk_cntw_sme_(), row_bytes = depth_padded * sizeof(nk_u16_t);
    for (nk_size_t position_begin = begin, position_end; position_begin < end; position_begin = position_end) {
        position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
        nk_start_sme_streaming_();
        nk_attention_stage_rows_mxfp6e3m2_sme_streaming_(codes + (position_begin - begin) * codes_stride, codes_stride,
                                                         scales + (position_begin - begin) * scales_stride,
                                                         scales_stride, position_end - position_begin, depth,
                                                         depth_padded, nk_attention_fold_base_sme_(exponent), staged);
        if (keys)
            nk_attention_write_keys_b16_sme_streaming_((nk_byte_t const *)staged, row_bytes, position_begin,
                                                       position_end, depth, depth_padded, (nk_u16_t *)plane);
        else
            nk_attention_write_values_b16_sme_streaming_((nk_byte_t const *)staged, row_bytes, position_begin,
                                                         position_end, depth, depth_padded, positions_padded,
                                                         (nk_u16_t *)plane);
        nk_stop_sme_streaming_();
    }
}

/** MXFP6 E3M2 append core: new rows' scale codes into each plane's scale rows, the plane refolded
 *  in place when its exponent entry moves, then the new rows through the pack's tile layouts. */
NUMKONG_INLINE void nk_attention_append_mxfp6e3m2_sme_(nk_mxfp6e3m2_cref_t const *keys,
                                                       nk_mxfp6e3m2_cref_t const *values, nk_u32_t const *append_counts,
                                                       nk_size_t key_stride, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_u16_t), codes_bytes = depth, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(
        key_value_head_count, vector_elements, row_bytes, key_offsets, segment_count);
    nk_size_t const scales_offset = exponents_offset +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    nk_align_(64) nk_u16_t staged[nk_attention_max_tile_sme_k * nk_attention_max_depth_sme_k];
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements, row_bytes, &row_segment, &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp6e3m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const scales_stride = stride * blocks / codes_bytes;
            nk_byte_t *plane = plane_index < key_value_head_count ? task.keys_plane : task.values_plane;
            nk_u8_t const *codes = (nk_u8_t const *)operand->elements + task.first_row * stride +
                                   task.key_value_head * codes_bytes;
            nk_u8_t const *scales = (nk_u8_t const *)operand->scales + task.first_row * scales_stride +
                                    task.key_value_head * blocks;
            nk_u8_t *scale_rows = nk_attention_plane_sources_serial_(key_value_packed, scales_offset,
                                                                     key_value_head_count, key_offsets, task.segment,
                                                                     plane_index, 0, blocks);
            nk_attention_copy_scale_rows_sme_streaming_(scales, scales_stride, task.rows, blocks,
                                                        scale_rows + task.length * blocks);
            nk_i8_t const exponent = nk_attention_plane_exponent_ue8m0_(scale_rows, blocks, end, blocks);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            if (exponent != *entry)
                nk_attention_refold_plane_sme_((nk_u16_t *)plane, scale_rows, *entry, exponent, task.length, depth,
                                               positions_padded, plane_index < key_value_head_count);
            nk_attention_write_plane_mxfp6e3m2_sme_(codes, stride, scales, scales_stride, exponent, task.length, end,
                                                    depth, depth_padded, positions_padded,
                                                    plane_index < key_value_head_count, plane, staged);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Stages @p rows MXFP8 E4M3 rows of codes and scale codes, @p codes_stride and @p scales_stride
 *  bytes apart, as bf16 under @p base into @p staged rows of @p depth_padded lanes. */
NUMKONG_OUTLINED void nk_attention_stage_rows_mxfp8e4m3_sme_streaming_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                                       nk_u8_t const *scales, nk_size_t scales_stride,
                                                                       nk_size_t rows, nk_size_t depth,
                                                                       nk_size_t depth_padded, nk_i32_t base,
                                                                       nk_u16_t *staged) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw();
    for (nk_size_t row_index = 0; row_index < rows; row_index++)
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index += tile_dimension) {
            nk_size_t const channels = nk_min_of_two(tile_dimension, depth - channel_index);
            svst1_u16(svwhilelt_b16_u64(0u, channels), staged + row_index * depth_padded + channel_index,
                      nk_decode_row_mxfp8e4m3_sme_(codes + row_index * codes_stride, scales + row_index * scales_stride,
                                                   channel_index, channels, base));
        }
}

/** Writes positions @p begin up to @p end of an MXFP8 E4M3 plane from appended rows of
 *  @p codes and @p scales, @p codes_stride and @p scales_stride bytes apart, a position tile
 *  at a time through @p staged into the key or value tile layout, under the fold base of the
 *  plane's entry @p exponent. */
NUMKONG_INLINE void nk_attention_write_plane_mxfp8e4m3_sme_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                            nk_u8_t const *scales, nk_size_t scales_stride,
                                                            nk_i8_t exponent, nk_size_t begin, nk_size_t end,
                                                            nk_size_t depth, nk_size_t depth_padded,
                                                            nk_size_t positions_padded, int keys, nk_byte_t *plane,
                                                            nk_u16_t *staged) {
    nk_size_t const tile_dimension = nk_cntw_sme_(), row_bytes = depth_padded * sizeof(nk_u16_t);
    for (nk_size_t position_begin = begin, position_end; position_begin < end; position_begin = position_end) {
        position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
        nk_start_sme_streaming_();
        nk_attention_stage_rows_mxfp8e4m3_sme_streaming_(codes + (position_begin - begin) * codes_stride, codes_stride,
                                                         scales + (position_begin - begin) * scales_stride,
                                                         scales_stride, position_end - position_begin, depth,
                                                         depth_padded, nk_attention_fold_base_sme_(exponent), staged);
        if (keys)
            nk_attention_write_keys_b16_sme_streaming_((nk_byte_t const *)staged, row_bytes, position_begin,
                                                       position_end, depth, depth_padded, (nk_u16_t *)plane);
        else
            nk_attention_write_values_b16_sme_streaming_((nk_byte_t const *)staged, row_bytes, position_begin,
                                                         position_end, depth, depth_padded, positions_padded,
                                                         (nk_u16_t *)plane);
        nk_stop_sme_streaming_();
    }
}

/** MXFP8 E4M3 append core: new rows' scale codes into each plane's scale rows, the plane refolded
 *  in place when its exponent entry moves, then the new rows through the pack's tile layouts. */
NUMKONG_INLINE void nk_attention_append_mxfp8e4m3_sme_(nk_mxfp8e4m3_cref_t const *keys,
                                                       nk_mxfp8e4m3_cref_t const *values, nk_u32_t const *append_counts,
                                                       nk_size_t key_stride, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_u16_t), codes_bytes = depth, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(
        key_value_head_count, vector_elements, row_bytes, key_offsets, segment_count);
    nk_size_t const scales_offset = exponents_offset +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    nk_align_(64) nk_u16_t staged[nk_attention_max_tile_sme_k * nk_attention_max_depth_sme_k];
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements, row_bytes, &row_segment, &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e4m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const scales_stride = stride * blocks / codes_bytes;
            nk_byte_t *plane = plane_index < key_value_head_count ? task.keys_plane : task.values_plane;
            nk_u8_t const *codes = (nk_u8_t const *)operand->elements + task.first_row * stride +
                                   task.key_value_head * codes_bytes;
            nk_u8_t const *scales = (nk_u8_t const *)operand->scales + task.first_row * scales_stride +
                                    task.key_value_head * blocks;
            nk_u8_t *scale_rows = nk_attention_plane_sources_serial_(key_value_packed, scales_offset,
                                                                     key_value_head_count, key_offsets, task.segment,
                                                                     plane_index, 0, blocks);
            nk_attention_copy_scale_rows_sme_streaming_(scales, scales_stride, task.rows, blocks,
                                                        scale_rows + task.length * blocks);
            nk_i8_t const exponent = nk_attention_plane_exponent_ue8m0_(scale_rows, blocks, end, blocks);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            if (exponent != *entry)
                nk_attention_refold_plane_sme_((nk_u16_t *)plane, scale_rows, *entry, exponent, task.length, depth,
                                               positions_padded, plane_index < key_value_head_count);
            nk_attention_write_plane_mxfp8e4m3_sme_(codes, stride, scales, scales_stride, exponent, task.length, end,
                                                    depth, depth_padded, positions_padded,
                                                    plane_index < key_value_head_count, plane, staged);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Stages @p rows MXFP8 E5M2 rows of codes and scale codes, @p codes_stride and @p scales_stride
 *  bytes apart, as bf16 under @p base into @p staged rows of @p depth_padded lanes. */
NUMKONG_OUTLINED void nk_attention_stage_rows_mxfp8e5m2_sme_streaming_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                                       nk_u8_t const *scales, nk_size_t scales_stride,
                                                                       nk_size_t rows, nk_size_t depth,
                                                                       nk_size_t depth_padded, nk_i32_t base,
                                                                       nk_u16_t *staged) NUMKONG_STREAMING_ {
    nk_size_t const tile_dimension = svcntw();
    for (nk_size_t row_index = 0; row_index < rows; row_index++)
        for (nk_size_t channel_index = 0; channel_index < depth; channel_index += tile_dimension) {
            nk_size_t const channels = nk_min_of_two(tile_dimension, depth - channel_index);
            svst1_u16(svwhilelt_b16_u64(0u, channels), staged + row_index * depth_padded + channel_index,
                      nk_decode_row_mxfp8e5m2_sme_(codes + row_index * codes_stride, scales + row_index * scales_stride,
                                                   channel_index, channels, base));
        }
}

/** Writes positions @p begin up to @p end of an MXFP8 E5M2 plane from appended rows of
 *  @p codes and @p scales, @p codes_stride and @p scales_stride bytes apart, a position tile
 *  at a time through @p staged into the key or value tile layout, under the fold base of the
 *  plane's entry @p exponent. */
NUMKONG_INLINE void nk_attention_write_plane_mxfp8e5m2_sme_(nk_u8_t const *codes, nk_size_t codes_stride,
                                                            nk_u8_t const *scales, nk_size_t scales_stride,
                                                            nk_i8_t exponent, nk_size_t begin, nk_size_t end,
                                                            nk_size_t depth, nk_size_t depth_padded,
                                                            nk_size_t positions_padded, int keys, nk_byte_t *plane,
                                                            nk_u16_t *staged) {
    nk_size_t const tile_dimension = nk_cntw_sme_(), row_bytes = depth_padded * sizeof(nk_u16_t);
    for (nk_size_t position_begin = begin, position_end; position_begin < end; position_begin = position_end) {
        position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
        nk_start_sme_streaming_();
        nk_attention_stage_rows_mxfp8e5m2_sme_streaming_(codes + (position_begin - begin) * codes_stride, codes_stride,
                                                         scales + (position_begin - begin) * scales_stride,
                                                         scales_stride, position_end - position_begin, depth,
                                                         depth_padded, nk_attention_fold_base_sme_(exponent), staged);
        if (keys)
            nk_attention_write_keys_b16_sme_streaming_((nk_byte_t const *)staged, row_bytes, position_begin,
                                                       position_end, depth, depth_padded, (nk_u16_t *)plane);
        else
            nk_attention_write_values_b16_sme_streaming_((nk_byte_t const *)staged, row_bytes, position_begin,
                                                         position_end, depth, depth_padded, positions_padded,
                                                         (nk_u16_t *)plane);
        nk_stop_sme_streaming_();
    }
}

/** MXFP8 E5M2 append core: new rows' scale codes into each plane's scale rows, the plane refolded
 *  in place when its exponent entry moves, then the new rows through the pack's tile layouts. */
NUMKONG_INLINE void nk_attention_append_mxfp8e5m2_sme_(nk_mxfp8e5m2_cref_t const *keys,
                                                       nk_mxfp8e5m2_cref_t const *values, nk_u32_t const *append_counts,
                                                       nk_size_t key_stride, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const key_value_head_count = header->key_value_head_count, segment_count = header->segments;
    nk_size_t const depth = header->depth, total_tasks = segment_count * key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), vector_elements = nk_cnth_sme_();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    nk_size_t const row_bytes = depth_padded * sizeof(nk_u16_t), codes_bytes = depth, blocks = depth / 32;
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_size_t const exponents_offset = nk_attention_plane_exponents_offset_serial_(
        key_value_head_count, vector_elements, row_bytes, key_offsets, segment_count);
    nk_size_t const scales_offset = exponents_offset +
                                    nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    nk_i8_t *plane_exponents = (nk_i8_t *)key_value_packed + exponents_offset;
    nk_align_(64) nk_u16_t staged[nk_attention_max_tile_sme_k * nk_attention_max_depth_sme_k];
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, vector_elements, row_bytes, &row_segment, &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, vector_elements);
        nk_size_t const end = task.length + task.rows;
        for (nk_size_t plane_index = task.key_value_head; plane_index < 2 * key_value_head_count;
             plane_index += key_value_head_count) {
            nk_mxfp8e5m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
            nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
            nk_size_t const scales_stride = stride * blocks / codes_bytes;
            nk_byte_t *plane = plane_index < key_value_head_count ? task.keys_plane : task.values_plane;
            nk_u8_t const *codes = (nk_u8_t const *)operand->elements + task.first_row * stride +
                                   task.key_value_head * codes_bytes;
            nk_u8_t const *scales = (nk_u8_t const *)operand->scales + task.first_row * scales_stride +
                                    task.key_value_head * blocks;
            nk_u8_t *scale_rows = nk_attention_plane_sources_serial_(key_value_packed, scales_offset,
                                                                     key_value_head_count, key_offsets, task.segment,
                                                                     plane_index, 0, blocks);
            nk_attention_copy_scale_rows_sme_streaming_(scales, scales_stride, task.rows, blocks,
                                                        scale_rows + task.length * blocks);
            nk_i8_t const exponent = nk_attention_plane_exponent_ue8m0_(scale_rows, blocks, end, blocks);
            nk_i8_t *entry = plane_exponents + 2 * task.segment * key_value_head_count + plane_index;
            if (exponent != *entry)
                nk_attention_refold_plane_sme_((nk_u16_t *)plane, scale_rows, *entry, exponent, task.length, depth,
                                               positions_padded, plane_index < key_value_head_count);
            nk_attention_write_plane_mxfp8e5m2_sme_(codes, stride, scales, scales_stride, exponent, task.length, end,
                                                    depth, depth_padded, positions_padded,
                                                    plane_index < key_value_head_count, plane, staged);
            *entry = exponent;
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Appends rows to an SME I8 pack through the pack's tile layouts, one position tile at a time,
 *  storing only the new positions' lanes. */
NUMKONG_INLINE void nk_attention_append_i8_sme_(nk_i8_t const *keys, nk_i8_t const *values,
                                                nk_u32_t const *append_counts, nk_size_t key_stride,
                                                nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin,
                                                nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const tile_dimension = nk_cntw_sme_(), position_multiple = nk_cnth_sme_();
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, tile_dimension);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, position_multiple, depth_padded, &row_segment, &first_row);
        nk_size_t const positions_padded = nk_size_round_up_to_multiple_(task.slot_positions, position_multiple);
        nk_size_t const end = task.length + task.rows;
        // One position tile at a time, so each K store covers a single tile
        for (nk_size_t position_begin = task.length, position_end; position_begin < end;
             position_begin = position_end) {
            position_end = nk_min_of_two(end, position_begin - position_begin % tile_dimension + tile_dimension);
            nk_size_t const source = task.first_row + position_begin - task.length,
                            rows = position_end - position_begin;
            nk_start_sme_streaming_();
            nk_attention_write_keys_i8_sme_streaming_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_i8_t),
                key_stride, position_begin, position_end, depth, depth_padded, (nk_u8_t *)task.keys_plane);
            nk_attention_write_values_i8_sme_streaming_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_i8_t),
                value_stride, position_begin, position_end, depth, depth_padded, positions_padded,
                (nk_u8_t *)task.values_plane);
            nk_stop_sme_streaming_();
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Shapes outside the tile fast-path envelope route to the width-agnostic serial kernel;
    // the rule is a pure function of the arguments and the machine, so pack and attention agree.
    bytes = depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_size_b16_sme_(key_value_head_count, depth, token_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_sme(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride,
                                                   nk_bf16_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_sme_k);
    }
    else {
        nk_attention_pack_directory_(
            key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count, tasks_begin,
            nk_cnth_sme_(), nk_size_round_up_to_multiple_(depth, nk_cntw_sme_()) * sizeof(nk_u16_t), nk_cap_sme_k);
        nk_start_sme_streaming_();
        nk_attention_pack_b16_sme_streaming_(keys, values, sizeof(nk_bf16_t), key_value_head_count, depth, key_offsets,
                                             key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                             tasks_begin, tasks_end);
        nk_stop_sme_streaming_();
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_bf16_t const *keys, nk_size_t key_stride,
                                                     nk_bf16_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_bf16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_bf16_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_bf16_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_packed_bf16_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_start_sme_streaming_();
    nk_attention_packed_b16_sme_streaming_(queries, sizeof(nk_bf16_t), key_value_packed, output, log_sum_exp,
                                           head_count, key_value_head_count, depth, query_offsets, query_stride,
                                           output_stride, scale, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_sme_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_backward_f32_sme_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                       key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                       output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                       tasks_begin, tasks_end, (nk_f32_t *)workspace);
    else
        nk_attention_backward_bf16_sme_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                        key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                        output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                        tasks_begin, tasks_end, (nk_byte_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_sme_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_f16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count,
                                                       nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_size_b16_sme_(key_value_head_count, depth, token_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_f16_sme(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                          nk_size_t *depth, nk_size_t *segments,
                                                          nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                          nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_f16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                  nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                  nk_size_t segment_count, nk_f16_t const *keys, nk_size_t key_stride,
                                                  nk_f16_t const *values, nk_size_t value_stride,
                                                  void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_f16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                      segment_count, key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                      nk_cap_sme_k);
    }
    else {
        nk_attention_pack_directory_(
            key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count, tasks_begin,
            nk_cnth_sme_(), nk_size_round_up_to_multiple_(depth, nk_cntw_sme_()) * sizeof(nk_u16_t), nk_cap_sme_k);
        nk_start_sme_streaming_();
        nk_attention_pack_b16_sme_streaming_(keys, values, sizeof(nk_f16_t), key_value_head_count, depth, key_offsets,
                                             key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                             tasks_begin, tasks_end);
        nk_stop_sme_streaming_();
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_f16_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *append_counts, nk_size_t segment_count,
                                                    nk_f16_t const *keys, nk_size_t key_stride, nk_f16_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_f16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                        tasks_begin, tasks_end);
    else
        nk_attention_append_f16_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                     tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_f16_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                              nk_size_t depth, nk_size_t query_token_count,
                                                              nk_size_t keys_before, nk_size_t keys_after,
                                                              nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_f16_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                    nk_size_t depth, nk_u32_t const *query_offsets,
                                                    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                    nk_size_t keys_after, nk_f16_t const *queries,
                                                    nk_size_t query_stride, void const *key_value_packed,
                                                    nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_packed_f16_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                        key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                        band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_start_sme_streaming_();
    nk_attention_packed_f16_sme_streaming_(queries, key_value_packed, output, log_sum_exp, head_count,
                                           key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                           scale, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                        nk_size_t token_count, nk_size_t segment_count,
                                                        nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1,
                                           depth * sizeof(nk_f32_t))
                : nk_attention_pack_size_b16_sme_(key_value_head_count, depth, token_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_sme(void const *key_value_packed,
                                                           nk_size_t *key_value_head_count, nk_size_t *depth,
                                                           nk_size_t *segments, nk_u32_t const **key_offsets,
                                                           nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                   nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride,
                                                   nk_e4m3_t const *values, nk_size_t value_stride,
                                                   void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_sme_k);
    }
    else {
        nk_attention_pack_directory_(
            key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count, tasks_begin,
            nk_cnth_sme_(), nk_size_round_up_to_multiple_(depth, nk_cntw_sme_()) * sizeof(nk_u16_t), nk_cap_sme_k);
        nk_start_sme_streaming_();
        nk_attention_pack_b16_sme_streaming_(keys, values, sizeof(nk_e4m3_t), key_value_head_count, depth, key_offsets,
                                             key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                             tasks_begin, tasks_end);
        nk_stop_sme_streaming_();
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                     nk_u32_t const *append_counts, nk_size_t segment_count,
                                                     nk_e4m3_t const *keys, nk_size_t key_stride,
                                                     nk_e4m3_t const *values, nk_size_t value_stride,
                                                     void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end,
                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_e4m3_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                      tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                               nk_size_t depth, nk_size_t query_token_count,
                                                               nk_size_t keys_before, nk_size_t keys_after,
                                                               nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                     nk_size_t depth, nk_u32_t const *query_offsets,
                                                     nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                     nk_size_t keys_after, nk_e4m3_t const *queries,
                                                     nk_size_t query_stride, void const *key_value_packed,
                                                     nk_f32_t *output, nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                     nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_packed_e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_start_sme_streaming_();
    nk_attention_packed_b16_sme_streaming_(queries, sizeof(nk_e4m3_t), key_value_packed, output, log_sum_exp,
                                           head_count, key_value_head_count, depth, query_offsets, query_stride,
                                           output_stride, scale, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_size_t token_count, nk_size_t segment_count,
                                                      nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_I8) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth)
                : nk_attention_pack_size_b8_sme_(key_value_head_count, depth, token_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_sme(void const *key_value_packed, nk_size_t *key_value_head_count,
                                                         nk_size_t *depth, nk_size_t *segments,
                                                         nk_u32_t const **key_offsets, nk_u32_t const **key_lengths,
                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                 nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                 nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride,
                                                 nk_i8_t const *values, nk_size_t value_stride, void *key_value_packed,
                                                 nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_i8_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                     key_stride, value_stride, key_value_packed, tasks_begin, tasks_end, nk_cap_sme_k);
    }
    else {
        nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths,
                                     segment_count, tasks_begin, nk_cnth_sme_(),
                                     nk_size_round_up_to_multiple_(depth, nk_cntw_sme_()), nk_cap_sme_k);
        nk_start_sme_streaming_();
        nk_attention_pack_i8_sme_streaming_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end);
        nk_stop_sme_streaming_();
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_i8_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                   nk_u32_t const *append_counts, nk_size_t segment_count,
                                                   nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values,
                                                   nk_size_t value_stride, void *key_value_packed,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_i8_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    else
        nk_attention_append_i8_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                    tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                             nk_size_t depth, nk_size_t query_token_count,
                                                             nk_size_t keys_before, nk_size_t keys_after,
                                                             nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                   nk_size_t depth, nk_u32_t const *query_offsets,
                                                   nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before,
                                                   nk_size_t keys_after, nk_i8_t const *queries, nk_size_t query_stride,
                                                   void const *key_value_packed, nk_f32_t *output,
                                                   nk_size_t output_stride, nk_f32_t *log_sum_exp,
                                                   nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_packed_i8_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                       depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                       tasks_end);
        return nk_success_k;
    }
    nk_start_sme_streaming_();
    nk_attention_packed_i8_sme_streaming_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_nvfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_NVFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth / 2 + depth / 16)
                : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, nk_cnth_sme_(),
                                           nk_attention_unit_bytes_nvfp4_sme_(depth, nk_cntw_sme_()));
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_nvfp4_sme(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_nvfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
                                                    nk_size_t segment_count, nk_nvfp4_cref_t const *keys,
                                                    nk_size_t key_stride, nk_nvfp4_cref_t const *values,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_nvfp4_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                        tasks_end, nk_cap_sme_k);
        return nk_success_k;
    }
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, nk_cnth_sme_(), nk_attention_unit_bytes_nvfp4_sme_(depth, nk_cntw_sme_()),
                                 nk_cap_sme_k);
    if (tasks_begin == 0) {
        nk_attention_packed_header_t *header = (nk_attention_packed_header_t *)key_value_packed;
        header->key_tensor_scale = nk_cross_tensor_scale_serial_(keys->tensor_scale);
        header->value_tensor_scale = nk_cross_tensor_scale_serial_(values->tensor_scale);
    }
    nk_cross_operand_t const key_operand = nk_cross_operand_serial_(nk_nvfp4_k, keys, key_stride);
    nk_cross_operand_t const value_operand = nk_cross_operand_serial_(nk_nvfp4_k, values, value_stride);
    nk_start_sme_streaming_();
    nk_attention_pack_nvfp4_sme_streaming_(key_operand, value_operand, key_value_head_count, depth, key_offsets,
                                           key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                           tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_nvfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_nvfp4_cref_t const *keys, nk_size_t key_stride,
                                                      nk_nvfp4_cref_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    nk_status_t const tensor_scales = nk_attention_append_tensor_scales_serial_(keys, values, key_value_packed);
    if (tensor_scales != nk_success_k) return tensor_scales;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_nvfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    else
        nk_attention_append_nvfp4_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_nvfp4_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_nvfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_packed_nvfp4_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(
        nk_cross_tensor_scale_serial_(queries->tensor_scale), header->key_tensor_scale);
    nk_f32_t const scale2 = nk_scale_f32_serial_(scale * NUMKONG_F32_LOG2E_ * factor.mantissa, factor.exponent);
    nk_cross_operand_t const query_operand = nk_cross_operand_serial_(nk_nvfp4_k, queries, query_stride);
    nk_start_sme_streaming_();
    nk_attention_packed_nvfp4_sme_streaming_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                             key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                             scale2, header->value_tensor_scale, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_nvfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_nvfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_nvfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_nvfp4_sme_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                     key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                     output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                     tasks_begin, tasks_end, (nk_f32_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                         nk_size_t token_count, nk_size_t segment_count,
                                                         nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP4) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Byte-code planes and their exponent table, or serial's raw caches past the tile envelope
    bytes = (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                 ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth / 2 + depth / 32)
                 : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, nk_cnth_sme_(),
                                            nk_attention_unit_bytes_mxfp4_sme_(depth, nk_cntw_sme_()))) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp4_sme(void const *key_value_packed,
                                                            nk_size_t *key_value_head_count, nk_size_t *depth,
                                                            nk_size_t *segments, nk_u32_t const **key_offsets,
                                                            nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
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
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_mxfp4_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                        segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                        tasks_end, nk_cap_sme_k);
        return nk_success_k;
    }
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, nk_cnth_sme_(), nk_attention_unit_bytes_mxfp4_sme_(depth, nk_cntw_sme_()),
                                 nk_cap_sme_k);
    nk_cross_operand_t const key_operand = nk_cross_operand_serial_(nk_mxfp4_k, keys, key_stride);
    nk_cross_operand_t const value_operand = nk_cross_operand_serial_(nk_mxfp4_k, values, value_stride);
    nk_start_sme_streaming_();
    nk_attention_pack_mxfp4_sme_streaming_(key_operand, value_operand, key_value_head_count, depth, key_offsets,
                                           key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                           tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp4_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                      nk_u32_t const *append_counts, nk_size_t segment_count,
                                                      nk_mxfp4_cref_t const *keys, nk_size_t key_stride,
                                                      nk_mxfp4_cref_t const *values, nk_size_t value_stride,
                                                      void *key_value_packed, nk_size_t tasks_begin,
                                                      nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_mxfp4_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                          tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp4_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp4_sme(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                nk_size_t depth, nk_size_t query_token_count,
                                                                nk_size_t keys_before, nk_size_t keys_after,
                                                                nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_size_t const tile_dimension = nk_cntw_sme_();
    if (depth > nk_attention_max_depth_sme_k || tile_dimension > nk_attention_max_tile_sme_k) {
        nk_attention_packed_mxfp4_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                          key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                          scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_cross_operand_t const query_operand = nk_cross_operand_serial_(nk_mxfp4_k, queries, query_stride);
    nk_start_sme_streaming_();
    nk_attention_packed_mxfp4_sme_streaming_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                             key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                             scale2, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    nk_attention_packed_exact_mxfp4_sme_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                         scale2, band, tile_dimension, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp4_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp4_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    int const tiled = depth <= nk_attention_max_depth_sme_k && nk_cntw_sme_() <= nk_attention_max_tile_sme_k;
    nk_start_sme_streaming_();
    nk_attention_backward_mxfp4_sme_streaming_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, tiled, (nk_f32_t *)workspace);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e2m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Tile planes, exponent table and scale rows, or serial's raw caches past the tile envelope
    bytes = (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                 ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth + depth / 32)
                 : nk_attention_pack_size_b16_sme_(key_value_head_count, depth, token_count, segment_count) +
                       nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, 0, depth / 32)) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e2m3_sme(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e2m3_sme(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e2m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_mxfp6e2m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_sme_k);
        return nk_success_k;
    }
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, nk_cnth_sme_(),
                                 nk_size_round_up_to_multiple_(depth, nk_cntw_sme_()) * sizeof(nk_u16_t), nk_cap_sme_k);
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, nk_cntw_sme_());
    {
        nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = depth_padded * sizeof(nk_u16_t);
        nk_size_t const scales_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count,
                                                                                    nk_cnth_sme_(), row_bytes,
                                                                                    key_offsets, segment_count) +
                                        nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
        nk_size_t const total_tasks = segment_count * key_value_head_count;
        for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end && task_idx < total_tasks; task_idx++) {
            nk_size_t const segment_idx = task_idx / key_value_head_count,
                            key_value_head_idx = task_idx % key_value_head_count;
            nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
                 plane_index += key_value_head_count) {
                nk_mxfp6e2m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
                nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
                nk_size_t const first_position = key_offsets[segment_idx];
                nk_u8_t *scale_rows = nk_attention_plane_sources_serial_(key_value_packed, scales_offset,
                                                                         key_value_head_count, key_offsets, segment_idx,
                                                                         plane_index, 0, blocks);
                nk_attention_copy_scale_rows_sme_streaming_(
                    (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                        key_value_head_idx * blocks,
                    stride * blocks / codes_bytes, position_count, blocks, scale_rows);
                nk_attention_pack_zero_rows_serial_(scale_rows, position_count, slot_positions, blocks);
            }
        }
    }
    nk_cross_operand_t const key_operand = nk_cross_operand_serial_(nk_mxfp6e2m3_k, keys, key_stride);
    nk_cross_operand_t const value_operand = nk_cross_operand_serial_(nk_mxfp6e2m3_k, values, value_stride);
    nk_start_sme_streaming_();
    nk_attention_pack_mxfp6e2m3_sme_streaming_(key_operand, value_operand, key_value_head_count, depth, key_offsets,
                                               key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                               tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e2m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp6e2m3_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp6e2m3_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_mxfp6e2m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp6e2m3_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                           tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e2m3_sme(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e2m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_size_t const tile_dimension = nk_cntw_sme_();
    if (depth > nk_attention_max_depth_sme_k || tile_dimension > nk_attention_max_tile_sme_k) {
        nk_attention_packed_mxfp6e2m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_cross_operand_t const query_operand = nk_cross_operand_serial_(nk_mxfp6e2m3_k, queries, query_stride);
    nk_start_sme_streaming_();
    nk_attention_packed_mxfp6e2m3_sme_streaming_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                                 key_value_head_count, depth, query_offsets, query_stride,
                                                 output_stride, scale2, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    nk_attention_packed_exact_mxfp6e2m3_sme_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                             key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                             scale2, band, tile_dimension, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e2m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e2m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e2m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    int const tiled = depth <= nk_attention_max_depth_sme_k && nk_cntw_sme_() <= nk_attention_max_tile_sme_k;
    nk_start_sme_streaming_();
    nk_attention_backward_mxfp6e2m3_sme_streaming_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, tiled, (nk_f32_t *)workspace);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp6e3m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Tile planes, exponent table and scale rows, or serial's raw caches past the tile envelope
    bytes = (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                 ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth + depth / 32)
                 : nk_attention_pack_size_b16_sme_(key_value_head_count, depth, token_count, segment_count) +
                       nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, 0, depth / 32)) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp6e3m2_sme(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp6e3m2_sme(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp6e3m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_mxfp6e3m2_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_sme_k);
        return nk_success_k;
    }
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, nk_cnth_sme_(),
                                 nk_size_round_up_to_multiple_(depth, nk_cntw_sme_()) * sizeof(nk_u16_t), nk_cap_sme_k);
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, nk_cntw_sme_());
    {
        nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = depth_padded * sizeof(nk_u16_t);
        nk_size_t const scales_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count,
                                                                                    nk_cnth_sme_(), row_bytes,
                                                                                    key_offsets, segment_count) +
                                        nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
        nk_size_t const total_tasks = segment_count * key_value_head_count;
        for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end && task_idx < total_tasks; task_idx++) {
            nk_size_t const segment_idx = task_idx / key_value_head_count,
                            key_value_head_idx = task_idx % key_value_head_count;
            nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
                 plane_index += key_value_head_count) {
                nk_mxfp6e3m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
                nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
                nk_size_t const first_position = key_offsets[segment_idx];
                nk_u8_t *scale_rows = nk_attention_plane_sources_serial_(key_value_packed, scales_offset,
                                                                         key_value_head_count, key_offsets, segment_idx,
                                                                         plane_index, 0, blocks);
                nk_attention_copy_scale_rows_sme_streaming_(
                    (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                        key_value_head_idx * blocks,
                    stride * blocks / codes_bytes, position_count, blocks, scale_rows);
                nk_attention_pack_zero_rows_serial_(scale_rows, position_count, slot_positions, blocks);
            }
        }
    }
    nk_cross_operand_t const key_operand = nk_cross_operand_serial_(nk_mxfp6e3m2_k, keys, key_stride);
    nk_cross_operand_t const value_operand = nk_cross_operand_serial_(nk_mxfp6e3m2_k, values, value_stride);
    nk_start_sme_streaming_();
    nk_attention_pack_mxfp6e3m2_sme_streaming_(key_operand, value_operand, key_value_head_count, depth, key_offsets,
                                               key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                               tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp6e3m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp6e3m2_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp6e3m2_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_mxfp6e3m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp6e3m2_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                           tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp6e3m2_sme(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp6e3m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_size_t const tile_dimension = nk_cntw_sme_();
    if (depth > nk_attention_max_depth_sme_k || tile_dimension > nk_attention_max_tile_sme_k) {
        nk_attention_packed_mxfp6e3m2_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_cross_operand_t const query_operand = nk_cross_operand_serial_(nk_mxfp6e3m2_k, queries, query_stride);
    nk_start_sme_streaming_();
    nk_attention_packed_mxfp6e3m2_sme_streaming_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                                 key_value_head_count, depth, query_offsets, query_stride,
                                                 output_stride, scale2, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    nk_attention_packed_exact_mxfp6e3m2_sme_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                             key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                             scale2, band, tile_dimension, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp6e3m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp6e3m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp6e3m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    int const tiled = depth <= nk_attention_max_depth_sme_k && nk_cntw_sme_() <= nk_attention_max_tile_sme_k;
    nk_start_sme_streaming_();
    nk_attention_backward_mxfp6e3m2_sme_streaming_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, tiled, (nk_f32_t *)workspace);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Tile planes, exponent table and scale rows, or serial's raw caches past the tile envelope
    bytes = (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                 ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth + depth / 32)
                 : nk_attention_pack_size_b16_sme_(key_value_head_count, depth, token_count, segment_count) +
                       nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, 0, depth / 32)) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e4m3_sme(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e4m3_sme(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e4m3_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_mxfp8e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_sme_k);
        return nk_success_k;
    }
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, nk_cnth_sme_(),
                                 nk_size_round_up_to_multiple_(depth, nk_cntw_sme_()) * sizeof(nk_u16_t), nk_cap_sme_k);
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, nk_cntw_sme_());
    {
        nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = depth_padded * sizeof(nk_u16_t);
        nk_size_t const scales_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count,
                                                                                    nk_cnth_sme_(), row_bytes,
                                                                                    key_offsets, segment_count) +
                                        nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
        nk_size_t const total_tasks = segment_count * key_value_head_count;
        for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end && task_idx < total_tasks; task_idx++) {
            nk_size_t const segment_idx = task_idx / key_value_head_count,
                            key_value_head_idx = task_idx % key_value_head_count;
            nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
                 plane_index += key_value_head_count) {
                nk_mxfp8e4m3_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
                nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
                nk_size_t const first_position = key_offsets[segment_idx];
                nk_u8_t *scale_rows = nk_attention_plane_sources_serial_(key_value_packed, scales_offset,
                                                                         key_value_head_count, key_offsets, segment_idx,
                                                                         plane_index, 0, blocks);
                nk_attention_copy_scale_rows_sme_streaming_(
                    (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                        key_value_head_idx * blocks,
                    stride * blocks / codes_bytes, position_count, blocks, scale_rows);
                nk_attention_pack_zero_rows_serial_(scale_rows, position_count, slot_positions, blocks);
            }
        }
    }
    nk_cross_operand_t const key_operand = nk_cross_operand_serial_(nk_mxfp8e4m3_k, keys, key_stride);
    nk_cross_operand_t const value_operand = nk_cross_operand_serial_(nk_mxfp8e4m3_k, values, value_stride);
    nk_start_sme_streaming_();
    nk_attention_pack_mxfp8e4m3_sme_streaming_(key_operand, value_operand, key_value_head_count, depth, key_offsets,
                                               key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                               tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e4m3_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp8e4m3_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp8e4m3_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_mxfp8e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp8e4m3_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                           tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e4m3_sme(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e4m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_size_t const tile_dimension = nk_cntw_sme_();
    if (depth > nk_attention_max_depth_sme_k || tile_dimension > nk_attention_max_tile_sme_k) {
        nk_attention_packed_mxfp8e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_cross_operand_t const query_operand = nk_cross_operand_serial_(nk_mxfp8e4m3_k, queries, query_stride);
    nk_start_sme_streaming_();
    nk_attention_packed_mxfp8e4m3_sme_streaming_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                                 key_value_head_count, depth, query_offsets, query_stride,
                                                 output_stride, scale2, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    nk_attention_packed_exact_mxfp8e4m3_sme_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                             key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                             scale2, band, tile_dimension, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e4m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e4m3_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e4m3_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    int const tiled = depth <= nk_attention_max_depth_sme_k && nk_cntw_sme_() <= nk_attention_max_tile_sme_k;
    nk_start_sme_streaming_();
    nk_attention_backward_mxfp8e4m3_sme_streaming_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, tiled, (nk_f32_t *)workspace);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_mxfp8e5m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count,
                                                             nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    // Tile planes, exponent table and scale rows, or serial's raw caches past the tile envelope
    bytes = (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k
                 ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth + depth / 32)
                 : nk_attention_pack_size_b16_sme_(key_value_head_count, depth, token_count, segment_count) +
                       nk_attention_plane_sources_size_serial_(key_value_head_count, token_count, 0, depth / 32)) +
            nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_mxfp8e5m2_sme(void const *key_value_packed,
                                                                nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_mxfp8e5m2_sme(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride, nk_mxfp8e5m2_cref_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (depth % 32 != 0) return nk_unexpected_dimensions_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k) {
        nk_attention_pack_mxfp8e5m2_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                            segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                            tasks_end, nk_cap_sme_k);
        return nk_success_k;
    }
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, nk_cnth_sme_(),
                                 nk_size_round_up_to_multiple_(depth, nk_cntw_sme_()) * sizeof(nk_u16_t), nk_cap_sme_k);
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, nk_cntw_sme_());
    {
        nk_size_t const codes_bytes = depth, blocks = depth / 32, row_bytes = depth_padded * sizeof(nk_u16_t);
        nk_size_t const scales_offset = nk_attention_plane_exponents_offset_serial_(key_value_head_count,
                                                                                    nk_cnth_sme_(), row_bytes,
                                                                                    key_offsets, segment_count) +
                                        nk_attention_plane_exponents_size_serial_(key_value_head_count, segment_count);
        nk_size_t const total_tasks = segment_count * key_value_head_count;
        for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end && task_idx < total_tasks; task_idx++) {
            nk_size_t const segment_idx = task_idx / key_value_head_count,
                            key_value_head_idx = task_idx % key_value_head_count;
            nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
            nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
            for (nk_size_t plane_index = key_value_head_idx; plane_index < 2 * key_value_head_count;
                 plane_index += key_value_head_count) {
                nk_mxfp8e5m2_cref_t const *operand = plane_index < key_value_head_count ? keys : values;
                nk_size_t const stride = plane_index < key_value_head_count ? key_stride : value_stride;
                nk_size_t const first_position = key_offsets[segment_idx];
                nk_u8_t *scale_rows = nk_attention_plane_sources_serial_(key_value_packed, scales_offset,
                                                                         key_value_head_count, key_offsets, segment_idx,
                                                                         plane_index, 0, blocks);
                nk_attention_copy_scale_rows_sme_streaming_(
                    (nk_u8_t const *)operand->scales + first_position * (stride * blocks / codes_bytes) +
                        key_value_head_idx * blocks,
                    stride * blocks / codes_bytes, position_count, blocks, scale_rows);
                nk_attention_pack_zero_rows_serial_(scale_rows, position_count, slot_positions, blocks);
            }
        }
    }
    nk_cross_operand_t const key_operand = nk_cross_operand_serial_(nk_mxfp8e5m2_k, keys, key_stride);
    nk_cross_operand_t const value_operand = nk_cross_operand_serial_(nk_mxfp8e5m2_k, values, value_stride);
    nk_start_sme_streaming_();
    nk_attention_pack_mxfp8e5m2_sme_streaming_(key_operand, value_operand, key_value_head_count, depth, key_offsets,
                                               key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                               tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_mxfp8e5m2_sme(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_u32_t const *append_counts, nk_size_t segment_count,
                                                          nk_mxfp8e5m2_cref_t const *keys, nk_size_t key_stride,
                                                          nk_mxfp8e5m2_cref_t const *values, nk_size_t value_stride,
                                                          void *key_value_packed, nk_size_t tasks_begin,
                                                          nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_sme_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sme_k || nk_cntw_sme_() > nk_attention_max_tile_sme_k)
        nk_attention_append_mxfp8e5m2_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                              tasks_begin, tasks_end);
    else
        nk_attention_append_mxfp8e5m2_sme_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                           tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_mxfp8e5m2_sme(nk_size_t head_count,
                                                                    nk_size_t key_value_head_count, nk_size_t depth,
                                                                    nk_size_t query_token_count, nk_size_t keys_before,
                                                                    nk_size_t keys_after, nk_workspace_t *workspace,
                                                                    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_mxfp8e5m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output,
    nk_size_t output_stride, nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_size_t const tile_dimension = nk_cntw_sme_();
    if (depth > nk_attention_max_depth_sme_k || tile_dimension > nk_attention_max_tile_sme_k) {
        nk_attention_packed_mxfp8e5m2_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
        return nk_success_k;
    }
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_cross_operand_t const query_operand = nk_cross_operand_serial_(nk_mxfp8e5m2_k, queries, query_stride);
    nk_start_sme_streaming_();
    nk_attention_packed_mxfp8e5m2_sme_streaming_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                                 key_value_head_count, depth, query_offsets, query_stride,
                                                 output_stride, scale2, band, tasks_begin, tasks_end);
    nk_stop_sme_streaming_();
    nk_attention_packed_exact_mxfp8e5m2_sme_(query_operand, key_value_packed, output, log_sum_exp, head_count,
                                             key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                             scale2, band, tile_dimension, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_mxfp8e5m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_mxfp8e5m2_sme(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after,
    nk_mxfp8e5m2_cref_t const *queries, nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient,
    nk_size_t query_gradient_stride, nk_f32_t *key_gradient, nk_f32_t *value_gradient,
    nk_size_t key_value_gradient_stride, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_sme_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_f32_sme_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    int const tiled = depth <= nk_attention_max_depth_sme_k && nk_cntw_sme_() <= nk_attention_max_tile_sme_k;
    nk_start_sme_streaming_();
    nk_attention_backward_mxfp8e5m2_sme_streaming_(
        queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient, key_gradient, value_gradient,
        head_count, depth, query_offsets, query_stride, output_stride, query_gradient_stride, key_value_gradient_stride,
        scale, band, tasks_begin, tasks_end, tiled, (nk_f32_t *)workspace);
    nk_stop_sme_streaming_();
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_SME

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_ARM64_SME_
#endif // NUMKONG_ARCH_ARM64_

#endif // NUMKONG_ATTENTION_SME_H
