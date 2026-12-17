/**
 *  @file include/numkong/attention/sapphireamx.h
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Panel-based FlashAttention kernels for Intel Sapphire Rapids AMX.
 *
 *  @sa c/numkong/attention.h
 *
 *  Implements band-masked scaled dot-product attention over a @b ragged batch of independent
 *  segments, O[s] = softmax(Q[s] × K[s]ᵀ · scale) × V[s] for each segment s.
 *
 *  BF16, E4M3, and I8 inputs, F32 outputs, any @c depth from 1 to 256: channels are zero-padded to
 *  32-deep AMX tiles internally, exact math, padded K channels add zero to every score, padded V
 *  channels are never stored back, and <tt>depth > 256</tt> takes the width-agnostic serial kernel from
 *  all entry points, so packing and attention always agree on the buffer format. E4M3 has no AMX
 *  tile type on Sapphire Rapids, so it widens to BF16 at the boundaries — K/V during packing, Q
 *  during tile loads — and shares every instruction of the BF16 panel pipeline, the @c dots
 *  family's E4M3 recipe. I8 keeps its own pipeline shape-for-shape: exact I32 scores via TDPBSSD
 *  over 64-channel-deep quad-interleaved tiles, softmax weights quantized to U8 as round(255 ·
 *  2^(s₂ − m₂)), the running-max position lands on 255, so the weight sum is never zero and the 255
 *  cancels in normalization, and P × V via TDPBUSD — the serial I8 kernel defines that contract.
 *
 *  The ragged form is the only form: transformer inference packs many variable-length segments into
 *  one token buffer, UForm's @c key_offsets and @c key_lengths convention, and a single-segment
 *  call is just <tt>segment_count == 1</tt>. Grouped-query attention is supported via
 *  @c key_value_head_count; cross-attention and pooling fall out of per-segment query counts that
 *  differ from the packed KV lengths — the attention pool is <tt>query_offsets = {0, 1, 2, …}</tt>, one
 *  learned query per segment. Band masking classifies each query block × KV panel tile: tiles
 *  outside the band are skipped, inside tiles run unmasked, and in tiles an edge crosses, row
 *  maxima cover only the row's own columns and weights outside them are zeroed with lane masks.
 *
 *  @section attention_sapphireamx_layout Tensor Layout
 *
 *  Q, K, V, and O all use the activations-natural layout of shape @b [tokens,heads,depth] with an
 *  explicit row stride in bytes: element (head, token, channel) lives at base + token · stride +
 *  (head · depth + channel) · sizeof(scalar). A fused QKV projection output of shape
 *  @b [tokens,3,hidden] is therefore consumable in place — pass interior pointers and 3 · hidden ·
 *  sizeof(scalar) strides, no copies.
 *
 *  Packing takes a [tasks_begin, tasks_end) window over the flat @b [segment,kv_head] grid and
 *  attention one over the flat @b [token,head] grid of query rows, so a parallel caller splits
 *  either grid across threads, one per physical core, without any second entry point. Tasks touch
 *  disjoint outputs: packing windows write disjoint tile blocks at offsets they derive from the
 *  segment slots, and only the window starting at task 0 writes the header and directory, so
 *  windows run in any order.
 *
 *  @section attention_sapphireamx_design Design
 *
 *  Classic FlashAttention tiling, Bᶜ = 32, interleaves a 16×32 score block, an online softmax, and
 *  a P × V accumulation. Ablation on that sequence shows the AMX work plus all tile moves cost ~275
 *  cycles per block while the online softmax chain costs ~600, the horizontal @c reduce_max and
 *  @c reduce_add chains, not the exponent, and the TMM → memory → ZMM output round-trip another
 *  ~400 — the matrix unit idles ~85% of the time. This kernel instead sweeps KV in @b panels of 512
 *  columns — FlashAttention with Bᶜ = 512, mathematically exact — with three structural choices,
 *  each validated by A/B measurement against the alternative it replaced:
 *
 *  @b 32-row register blocking accumulates scores as a 2×2 grid of TMM tiles, two 16-row Q tiles ×
 *  two 16-column K tiles, so every loaded operand tile feeds two MACs: one tile load per
 *  @c tdpbf16ps in both matmuls, versus 1.5 for the 16-row variant this replaced, and all
 *  per-query-block fixed costs amortize over twice the rows. P × V holds four F32 accumulator tiles
 *  TMM-resident per 32-channel slice of the head across the panel's whole depth; the accumulator
 *  crosses into ZMM once per panel per slice, fused with the online correction as a single FMA: O =
 *  O · 2^(m_old − m_new) + O_panel.
 *
 *  @b KV-reuse chunking shares each KV panel sweep across four 32-row query blocks, cutting
 *  packed-K/V traffic 4×. At 16K-token sequences, the Large-tier segment budget, where K+V no
 *  longer fit in L2, this alone is worth ~1.45×.
 *
 *  @b Base-2 streaming softmax computes softmax(x) = softmax₂(x · log₂e), with log₂e folded into
 *  the score scale, so the exponent is 2^r with an @b exact range reduction, r = x − round(x), no
 *  Cody-Waite ladder, and a shorter polynomial. The pass is row-major with running sums in
 *  registers: one horizontal reduction per row per panel, no per-block online state. The exponent's
 *  lower clamp is −125, keeping the smallest result 2⁻¹²⁵ a @b normal float: values in the last 1.7
 *  octaves above F32's true limit are denormal, and one denormal operand in the correction FMA
 *  costs a ~150-cycle FP assist per element — measured as a 2.5× whole-kernel slowdown.
 *
 *  Rejected by measurement: exp/P × V instruction interleaving — wins at 16-row blocking, loses at
 *  32-row where the vector stage dominates each step — sigmoid scoring, the division costs what the
 *  max/sum bookkeeping saves, and software prefetching.
 *
 *  Measured on a single Sapphire Rapids core, Xeon 8468 at ~3.2 GHz sustained, BF16, <tt>depth = 128</tt>:
 *  ~0.63 TFLOPS at <tt>q = kv = 256</tt>, ~0.82 at 1024², ~0.80 at 4096², ~0.81 at 16384², against ~3.4
 *  TFLOPS @c tdpbf16ps peak and ~0.36 TFLOPS for the classic Bᶜ=32 flash schedule this kernel
 *  replaces. On a ragged 52-segment batch, a 128–4096-token mix, task-parallel scaling reaches ~96%
 *  efficiency at one thread per physical core.
 *
 *  @section attention_sapphireamx_packing Packed KV Format
 *
 *  <tt>[64 B header][directory][segment 0 tiles][segment 1 tiles]…</tt>, where the packed directory is
 *  <tt>nk_u64_t tile_offsets[segment_count]</tt>, bytes relative to the first tile block, followed by
 *  <tt>nk_u32_t key_offsets[segment_count + 1]</tt> and <tt>nk_u32_t key_lengths[segment_count]</tt>, padded to
 *  64 bytes. Every segment's slot is zero-padded to a multiple of 32 and its channels to a
 *  multiple of 32; each block holds K tiles for all KV heads, then V tiles, always as BF16
 *  regardless of the input dtype. K is packed transposed for Q × Kᵀ as pair-interleaved B-tiles
 *  <tt>[kv_tile][depth_tile]</tt> — @c kv_tile is 16 positions, @c depth_tile is 32 channels. V is packed
 *  for P × V as pair-interleaved B-tiles <tt>[depth_tile_idx][position_block_idx]</tt> — depth-major so
 *  each output tile's depth accumulation streams contiguous 1 KB tiles, one depth tile is 16
 *  channels, one position block is 32 positions. Zero-padded K rows yield zero scores, which the
 *  column-bounded softmax turns into zero weights; padded V rows and channels are multiplied by
 *  those zero weights or skipped at the final store.
 *
 *  The kernel keeps ~350 KB of scratch on the stack: a 64 KB F32 score panel, a 32 KB BF16 weight
 *  panel, four 32 KB output accumulators, and 64 KB of packed Q tiles.
 *
 *  @section attention_sapphireamx_instructions Relevant Instructions
 *
 *  @verbatim
 *  Intrinsic                   Instruction                     Sapphire
 *  _tile_dpbf16ps              TDPBF16PS (TMM, TMM, TMM)       16cy throughput (16×16×32)
 *  _tile_loadd                 TILELOADD (TMM, MEM)            ~8cy @ p23, ~45cy latency
 *  _tile_stored                TILESTORED (MEM, TMM)           ~16cy @ p49
 *  _mm512_cvtneps_pbh          VCVTNEPS2BF16 (YMM, ZMM)        4cy @ p05
 *  _mm256_permutex2var_epi16   VPERMT2W (YMM, YMM, YMM)        3cy @ p5
 *  @endverbatim
 */
#ifndef NUMKONG_ATTENTION_SAPPHIREAMX_H
#define NUMKONG_ATTENTION_SAPPHIREAMX_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SAPPHIREAMX_

#include "numkong/attention/serial.h" // shared packed-KV header/directory, width-agnostic fallback
#include "numkong/each/skylake.h"     // `nk_exp2_f32x16_skylake_`, `nk_exp2_u8_i32x16_skylake_`
#include "numkong/reduce/skylake.h"   // `nk_reduce_add_f32x16_skylake_`, `nk_reduce_max_f32x16_skylake_`
#include "numkong/dots/sapphireamx.h" // `nk_amx_tile_configure_sapphireamx_`, tile transposer, FP8 loaders

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(                                                                                                       \
    __attribute__((target(                                                                                                          \
        "avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx512vbmi,avx512bf16,f16c,fma,bmi,bmi2,amx-tile,amx-bf16,amx-int8"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "avx512vbmi", "avx512bf16", \
                   "f16c", "fma", "bmi", "bmi2", "amx-tile", "amx-bf16", "amx-int8")
#endif

enum {

    /** KV panel width in positions; the 32-row F32 score panel (64 KB) stays L2-resident. */
    nk_attention_panel_sapphireamx_k = 512,

    /** Count of 32-row query blocks sharing one KV panel sweep; bounds packed-K/V re-reads at long
     *  context lengths. */
    nk_attention_chunk_sapphireamx_k = 4,

    /** Widest head this backend handles in tiles; larger heads route to the serial kernel. */
    nk_attention_max_depth_sapphireamx_k = 256,
};

/** Loads a 16×32 BF16 A-tile from rows @p source_stride bytes apart, zero-padding its edges. */
NUMKONG_INLINE void nk_attention_gather_bf16_sapphireamx_(nk_dots_bf16_a16x32_sapphireamx_t *tile, void const *source,
                                                          nk_size_t source_stride, nk_size_t valid_positions,
                                                          nk_size_t valid_columns) {
    nk_dots_bf16_load_a_sapphireamx_(tile, (nk_bf16_t const *)source, source_stride, valid_positions, valid_columns);
}

NUMKONG_INLINE void nk_attention_gather_e4m3_sapphireamx_(nk_dots_bf16_a16x32_sapphireamx_t *tile, void const *source,
                                                          nk_size_t source_stride, nk_size_t valid_positions,
                                                          nk_size_t valid_columns) {
    nk_dots_load_a_e4m3_sapphireamx_(tile, (nk_e4m3_t const *)source, source_stride, 0, 0, valid_positions,
                                     valid_columns);
}

/** Loads two V rows of 16 channels as BF16 for pair-interleaving; dead rows/channels zero. */
NUMKONG_INLINE void nk_attention_v_rows_bf16_sapphireamx_(void const *row_a, void const *row_b, int a_live, int b_live,
                                                          __mmask16 columns_m16, __m256i *a_bf16x16,
                                                          __m256i *b_bf16x16) {
    *a_bf16x16 = a_live ? _mm256_maskz_loadu_epi16(columns_m16, row_a) : _mm256_setzero_si256();
    *b_bf16x16 = b_live ? _mm256_maskz_loadu_epi16(columns_m16, row_b) : _mm256_setzero_si256();
}

/** One 32-lane E4M3 → BF16 conversion covers both rows, packed into the two 128-bit halves. */
NUMKONG_INLINE void nk_attention_v_rows_e4m3_sapphireamx_(void const *row_a, void const *row_b, int a_live, int b_live,
                                                          __mmask16 columns_m16, __m256i *a_bf16x16,
                                                          __m256i *b_bf16x16) {
    __m128i a_e4m3x16 = a_live ? _mm_maskz_loadu_epi8(columns_m16, row_a) : _mm_setzero_si128();
    __m128i b_e4m3x16 = b_live ? _mm_maskz_loadu_epi8(columns_m16, row_b) : _mm_setzero_si128();
    __m256i both_e4m3x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(a_e4m3x16), b_e4m3x16, 1);
    __m512i both_bf16x32 = nk_e4m3x32_to_bf16x32_icelake_(both_e4m3x32);
    *a_bf16x16 = _mm512_castsi512_si256(both_bf16x32);
    *b_bf16x16 = _mm512_extracti64x4_epi64(both_bf16x32, 1);
}

/** Bytes of a pack of BF16 tiles, 32 positions each, past the AMX envelope in serial F32. Shapes
 *  outside it route to the width-agnostic serial kernel, a pure function of the arguments, so pack
 *  and attention always agree. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_sapphireamx_(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_size_t token_count, nk_size_t segment_count) {
    if (depth > nk_attention_max_depth_sapphireamx_k)
        return nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth * sizeof(nk_f32_t));
    return nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 32,
                                    nk_size_round_up_to_multiple_(depth, 32) * sizeof(nk_bf16_t));
}

/** Stores a transposed 1 KB K B-tile, whose 64-byte rows hold one 32-bit lane per position, with
 *  its positions moved up by @p first_position, keeping the output tile's positions below that. */
NUMKONG_INLINE void nk_attention_store_key_tile_sapphireamx_(void const *transposed_tile, void *tile_output,
                                                             nk_size_t first_position) {
    __mmask16 const new_m16 = (__mmask16)(0xFFFFu << first_position);
    __m512i const source_lanes_i32x16 = _mm512_sub_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32((int)first_position));
    for (nk_size_t i = 0; i < 1024; i += 64)
        // Masked stores never load the destination, so packing a fresh buffer reads no garbage.
        _mm512_mask_storeu_epi32(
            (nk_byte_t *)tile_output + i, new_m16,
            _mm512_permutexvar_epi32(source_lanes_i32x16, _mm512_load_si512((nk_byte_t const *)transposed_tile + i)));
}

/** Interleaves two BF16 V rows of 16 channels into one 32-element pair of a V tile, keeping the
 *  stored first row when @p first_position, the pair's rows already stored, is one. */
NUMKONG_INLINE void nk_attention_store_value_pair_sapphireamx_(__m256i a_bf16x16, __m256i b_bf16x16,
                                                               __m256i interleave_index_u16x16,
                                                               __m256i interleave_index_high_u16x16,
                                                               nk_size_t first_position, nk_bf16_t *pair_output) {
    __mmask16 const new_m16 = (__mmask16) ~(0x5555u * first_position);
    _mm256_mask_storeu_epi16(pair_output, new_m16,
                             _mm256_permutex2var_epi16(a_bf16x16, interleave_index_u16x16, b_bf16x16));
    _mm256_mask_storeu_epi16(pair_output + 16, new_m16,
                             _mm256_permutex2var_epi16(a_bf16x16, interleave_index_high_u16x16, b_bf16x16));
}

/** Writes the positions from @p begin to @p end that fall in the 32-position V tile starting at
 *  position @p tile_first, reading rows @p element_bytes wide from @p channels_first, which holds
 *  the row of position @p begin. */
NUMKONG_INLINE void nk_attention_pack_value_tile_sapphireamx_(nk_byte_t const *channels_first, nk_size_t value_stride,
                                                              nk_size_t element_bytes, __mmask16 columns_m16,
                                                              nk_size_t tile_first, nk_size_t begin, nk_size_t end,
                                                              nk_bf16_t *tile_output) {
    __m256i const interleave_index_u16x16 = _mm256_setr_epi16( //
        0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    __m256i const interleave_index_high_u16x16 = _mm256_setr_epi16( //
        8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    for (nk_size_t pair = 0; pair < 16; pair++) {
        nk_size_t const row_a = tile_first + pair * 2, row_b = row_a + 1;
        if (row_b < begin) continue;
        int const a_live = row_a >= begin && row_a < end, b_live = row_b < end;
        nk_byte_t const *row_a_ptr = a_live ? channels_first + (row_a - begin) * value_stride : channels_first;
        nk_byte_t const *row_b_ptr = b_live ? channels_first + (row_b - begin) * value_stride : channels_first;
        __m256i a_bf16x16, b_bf16x16;
        if (element_bytes == sizeof(nk_bf16_t))
            nk_attention_v_rows_bf16_sapphireamx_(row_a_ptr, row_b_ptr, a_live, b_live, columns_m16, &a_bf16x16,
                                                  &b_bf16x16);
        else
            nk_attention_v_rows_e4m3_sapphireamx_(row_a_ptr, row_b_ptr, a_live, b_live, columns_m16, &a_bf16x16,
                                                  &b_bf16x16);
        nk_attention_store_value_pair_sapphireamx_(a_bf16x16, b_bf16x16, interleave_index_u16x16,
                                                   interleave_index_high_u16x16, begin > row_a,
                                                   tile_output + pair * 32);
    }
}

/** Writes positions @p begin to @p end of one K/V head as BF16 tiles, from rows of BF16 or E4M3
 *  elements @p element_bytes wide, @p keys and @p values pointing at position @p begin's channels.
 *  Touched tiles hold zero past @p end and keep their positions before @p begin. */
NUMKONG_INLINE void nk_attention_pack_rows_sapphireamx_(                                //
    void const *keys, nk_size_t key_stride, void const *values, nk_size_t value_stride, //
    nk_size_t element_bytes, nk_size_t depth, nk_size_t begin, nk_size_t end,           //
    nk_size_t position_blocks, nk_bf16_t *keys_head_tiles, nk_bf16_t *values_head_tiles) {

    nk_size_t const tile_elements = 512;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32);
    nk_size_t const depth_tiles = depth_padded / 32;
    nk_size_t const dim_tiles = depth_padded / 16;

    // K: gather 16 (strided) rows × 32 channels as BF16, transpose into the pair-interleaved
    // B-tile the same way the `dots` packer does, tiles ordered [kv_tile][depth_tile].
    for (nk_size_t position_tile_idx = begin / 16; position_tile_idx * 16 < end; position_tile_idx++) {
        nk_size_t const position_start = position_tile_idx * 16;
        nk_size_t const first_position = begin > position_start ? begin - position_start : 0;
        nk_size_t const valid_positions = (end - position_start < 16 ? end - position_start : 16) - first_position;
        nk_byte_t const *source_rows = (nk_byte_t const *)keys + (position_start + first_position - begin) * key_stride;
        for (nk_size_t depth_tile = 0; depth_tile < depth_tiles; depth_tile++) {
            nk_size_t const channel_start = depth_tile * 32;
            nk_size_t const valid_columns = (channel_start + 32 <= depth) ? 32
                                            : (channel_start < depth)     ? depth - channel_start
                                                                          : 0;
            nk_byte_t const *source = source_rows + channel_start * element_bytes;
            nk_dots_bf16_a16x32_sapphireamx_t source_tile;
            nk_dots_bf16_b32x16_sapphireamx_t transposed_tile;
            if (element_bytes == sizeof(nk_bf16_t))
                nk_attention_gather_bf16_sapphireamx_(&source_tile, source, key_stride, valid_positions, valid_columns);
            else
                nk_attention_gather_e4m3_sapphireamx_(&source_tile, source, key_stride, valid_positions, valid_columns);
            nk_dots_pack_bf16_transposed_sapphireamx_(&source_tile, &transposed_tile);
            nk_attention_store_key_tile_sapphireamx_(
                &transposed_tile, keys_head_tiles + (position_tile_idx * depth_tiles + depth_tile) * tile_elements,
                first_position);
        }
    }

    // V: interleave consecutive position pairs per 16-channel column group with one VPERMT2W
    // per pair, tiles ordered [depth_tile][position_block] (depth-major streaming for P × V).
    for (nk_size_t depth_tile_idx = 0; depth_tile_idx < dim_tiles; depth_tile_idx++) {
        nk_size_t const channel_start = depth_tile_idx * 16;
        nk_size_t const valid_columns = (channel_start + 16 <= depth) ? 16
                                        : (channel_start < depth)     ? depth - channel_start
                                                                      : 0;
        __mmask16 const columns_m16 = (__mmask16)((1u << valid_columns) - 1);
        nk_byte_t const *channels_first = (nk_byte_t const *)values + channel_start * element_bytes;
        for (nk_size_t position_block_idx = begin / 32; position_block_idx * 32 < end; position_block_idx++)
            nk_attention_pack_value_tile_sapphireamx_(
                channels_first, value_stride, element_bytes, columns_m16, position_block_idx * 32, begin, end,
                values_head_tiles + (depth_tile_idx * position_blocks + position_block_idx) * tile_elements);
    }
    nk_compiler_barrier_sapphireamx_();
}

/** BF16 and E4M3 packing core, rows @p element_bytes wide: K/V become BF16 AMX tiles sized by each
 *  segment's slot and zero past its keys. Each window derives its tile offsets from @p key_offsets,
 *  so windows run in any order. */
NUMKONG_INLINE void nk_attention_pack_sapphireamx_(                       //
    void const *keys, void const *values, nk_size_t element_bytes,        //
    nk_size_t key_value_head_count, nk_size_t depth,                      //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,             //
    nk_size_t segment_count,                                              //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed, //
    nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_size_t const dim_tiles = nk_size_round_up_to_multiple_(depth, 32) / 16;
    nk_size_t const unit_bytes = dim_tiles * 16 * sizeof(nk_bf16_t);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 32, unit_bytes, nk_cap_sapphireamx_k);
    char *tiles_base = (char *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                       nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t tile_segment = 0;
    nk_u64_t tile_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; tile_segment < segment_idx; tile_segment++)
            tile_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, tile_segment), key_value_head_count, 32, unit_bytes);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_blocks = nk_size_divide_round_up_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), 32);
        nk_size_t const bytes_per_head = position_blocks * 32 * unit_bytes;
        nk_size_t const head_bytes = key_value_head_idx * depth * element_bytes;
        nk_bf16_t *keys_head_tiles = (nk_bf16_t *)(tiles_base + tile_offset + key_value_head_idx * bytes_per_head);
        nk_bf16_t *values_head_tiles = (nk_bf16_t *)(tiles_base + tile_offset +
                                                     (key_value_head_count + key_value_head_idx) * bytes_per_head);
        nk_attention_pack_rows_sapphireamx_(
            (nk_byte_t const *)keys + key_offsets[segment_idx] * key_stride + head_bytes, key_stride,
            (nk_byte_t const *)values + key_offsets[segment_idx] * value_stride + head_bytes, value_stride,
            element_bytes, depth, 0, position_count, position_blocks, keys_head_tiles, values_head_tiles);
        nk_attention_pack_zero_rows_serial_(keys_head_tiles, nk_size_divide_round_up_(position_count, 16),
                                            position_blocks * 2, 16 * unit_bytes);
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < dim_tiles; depth_tile_idx++)
            nk_attention_pack_zero_rows_serial_(values_head_tiles + depth_tile_idx * position_blocks * 512,
                                                nk_size_divide_round_up_(position_count, 32), position_blocks, 1024);
    }
}

/** BF16 and E4M3 append core: rows of each task's K/V head after its segment's keys, through the
 *  pack's own tile writer, and the segment's length advanced with its last head. */
NUMKONG_INLINE void nk_attention_append_sapphireamx_(void const *keys, void const *values, nk_size_t element_bytes,
                                                     nk_u32_t const *append_counts, nk_size_t key_stride,
                                                     nk_size_t value_stride, void *key_value_packed,
                                                     nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const unit_bytes = nk_size_round_up_to_multiple_(depth, 32) * sizeof(nk_bf16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 32, unit_bytes, &row_segment, &first_row);
        nk_size_t const head_bytes = task.key_value_head * depth * element_bytes;
        nk_attention_pack_rows_sapphireamx_(
            (nk_byte_t const *)keys + task.first_row * key_stride + head_bytes, key_stride,
            (nk_byte_t const *)values + task.first_row * value_stride + head_bytes, value_stride, element_bytes, depth,
            task.length, task.length + task.rows, nk_size_divide_round_up_(task.slot_positions, 32),
            (nk_bf16_t *)task.keys_plane, (nk_bf16_t *)task.values_plane);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Writes the positions from @p begin to @p end that fall in the 64-position I8 V tile starting at
 *  position @p tile_first, one 64-byte quad of positions per 16 channels, from rows whose position
 *  @p begin starts at @p channels_first. */
NUMKONG_INLINE void nk_attention_pack_value_tile_i8_sapphireamx_(nk_byte_t const *channels_first,
                                                                 nk_size_t value_stride, nk_size_t valid_columns,
                                                                 nk_size_t tile_first, nk_size_t begin, nk_size_t end,
                                                                 nk_i8_t *tile_output) {
    // VPERMB interleaves four V rows for the TDPBUSD right operand.
    __m512i const quad_interleave_index_u8x64 = _mm512_setr_epi32( //
        0x30201000, 0x31211101, 0x32221202, 0x33231303,            //
        0x34241404, 0x35251505, 0x36261606, 0x37271707,            //
        0x38281808, 0x39291909, 0x3A2A1A0A, 0x3B2B1B0B,            //
        0x3C2C1C0C, 0x3D2D1D0D, 0x3E2E1E0E, 0x3F2F1F0F);
    for (nk_size_t quad = 0; quad < 16; quad++) {
        nk_size_t const row_first = tile_first + quad * 4;
        if (row_first + 4 <= begin) continue;
        __m512i quad_i8x64 = _mm512_setzero_si512();
        for (nk_size_t row = 0; row < 4; row++) {
            if (row_first + row < begin || row_first + row >= end) continue;
            nk_b128_vec_t row_vec;
            nk_partial_load_b8x16_skylake_(channels_first + (row_first + row - begin) * value_stride, &row_vec,
                                           valid_columns);
            quad_i8x64 = _mm512_mask_broadcast_i32x4(quad_i8x64, (__mmask16)(0xFu << (row * 4)), row_vec.xmm);
        }
        // Each byte holds row `byte % 4` of the quad; rows stored before `begin` keep their bytes.
        nk_size_t const first_position = begin > row_first ? begin - row_first : 0;
        __mmask64 const new_m64 = ~(__mmask64)(((1ull << first_position) - 1) * 0x1111111111111111ull);
        _mm512_mask_storeu_epi8(tile_output + quad * 64, new_m64,
                                _mm512_permutexvar_epi8(quad_interleave_index_u8x64, quad_i8x64));
    }
}

/** Stores the positions @p begin to @p end of one I8 K/V head as raw 64-deep tiles, @p keys and
 *  @p values pointing at position @p begin's channels: K as quad-interleaved B-tiles, V as tiles of
 *  position quads. Touched tiles hold zero past @p end and keep their positions before @p begin. */
NUMKONG_INLINE void nk_attention_pack_rows_i8_sapphireamx_(                                   //
    nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values, nk_size_t value_stride, //
    nk_size_t depth, nk_size_t begin, nk_size_t end, nk_size_t position_blocks,               //
    nk_i8_t *keys_head_tiles, nk_i8_t *values_head_tiles) {

    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 64);
    nk_size_t const depth_tiles = depth_padded / 64; // I8 tiles are 64 channels deep, not 32
    nk_size_t const dim_tiles = depth_padded / 16;
    nk_size_t const tile_bytes = 1024;

    // K: gather 16 (strided) rows × 64 channels, transpose into the quad-interleaved
    // B-tile the same way the `dots` I8 packer does, tiles ordered [kv_tile][depth_tile].
    for (nk_size_t position_tile_idx = begin / 16; position_tile_idx * 16 < end; position_tile_idx++) {
        nk_size_t const position_start = position_tile_idx * 16;
        nk_size_t const first_position = begin > position_start ? begin - position_start : 0;
        nk_size_t const valid_positions = (end - position_start < 16 ? end - position_start : 16) - first_position;
        nk_i8_t const *source_rows = (nk_i8_t const *)((nk_byte_t const *)keys +
                                                       (position_start + first_position - begin) * key_stride);
        for (nk_size_t depth_tile = 0; depth_tile < depth_tiles; depth_tile++) {
            nk_size_t const channel_start = depth_tile * 64;
            nk_size_t const valid_columns = (channel_start + 64 <= depth) ? 64
                                            : (channel_start < depth)     ? depth - channel_start
                                                                          : 0;
            nk_dots_i8_a16x64_sapphireamx_t source_tile;
            nk_dots_i8_b64x16_sapphireamx_t transposed_tile;
            nk_dots_i8_load_a_sapphireamx_(&source_tile, source_rows + channel_start, key_stride, valid_positions,
                                           valid_columns);
            nk_dots_pack_i8_transposed_sapphireamx_(&source_tile, &transposed_tile);
            nk_attention_store_key_tile_sapphireamx_(
                &transposed_tile, keys_head_tiles + (position_tile_idx * depth_tiles + depth_tile) * tile_bytes,
                first_position);
        }
    }

    // Depth-major V tiles stream consecutive position quads into the matrix product.
    for (nk_size_t depth_tile_idx = 0; depth_tile_idx < dim_tiles; depth_tile_idx++) {
        nk_size_t const channel_start = depth_tile_idx * 16;
        nk_size_t const valid_columns = (channel_start + 16 <= depth) ? 16
                                        : (channel_start < depth)     ? depth - channel_start
                                                                      : 0;
        for (nk_size_t position_block_idx = begin / 64; position_block_idx * 64 < end; position_block_idx++)
            nk_attention_pack_value_tile_i8_sapphireamx_(
                (nk_byte_t const *)values + channel_start, value_stride, valid_columns, position_block_idx * 64, begin,
                end, values_head_tiles + (depth_tile_idx * position_blocks + position_block_idx) * tile_bytes);
    }
    nk_compiler_barrier_sapphireamx_();
}

/** I8 append core: rows of each task's K/V head after its segment's keys, through the pack's own
 *  tile writer, and the segment's length advanced with its last head. */
NUMKONG_INLINE void nk_attention_append_i8_sapphireamx_(nk_i8_t const *keys, nk_i8_t const *values,
                                                        nk_u32_t const *append_counts, nk_size_t key_stride,
                                                        nk_size_t value_stride, void *key_value_packed,
                                                        nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 64, nk_size_round_up_to_multiple_(depth, 64), &row_segment,
            &first_row);
        nk_attention_pack_rows_i8_sapphireamx_(
            (nk_i8_t const *)((nk_byte_t const *)keys + task.first_row * key_stride) + task.key_value_head * depth,
            key_stride,
            (nk_i8_t const *)((nk_byte_t const *)values + task.first_row * value_stride) + task.key_value_head * depth,
            value_stride, depth, task.length, task.length + task.rows,
            nk_size_divide_round_up_(task.slot_positions, 64), (nk_i8_t *)task.keys_plane,
            (nk_i8_t *)task.values_plane);
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Per-call scratch: score/weight panels, output accumulators, packed Q tiles of 64 KB. */
typedef struct {
    nk_align_(64) nk_f32_t scores_panel[32 * nk_attention_panel_sapphireamx_k];
    nk_align_(64) nk_bf16_t weights_panel[32 * nk_attention_panel_sapphireamx_k];
    nk_align_(64) nk_f32_t o_acc[nk_attention_chunk_sapphireamx_k][32 * nk_attention_max_depth_sapphireamx_k];
    nk_dots_bf16_a16x32_sapphireamx_t q_tiles[nk_attention_chunk_sapphireamx_k][2][8];
} nk_attention_scratch_sapphireamx_t;

/** Lanes of the 16-column chunk at @p chunk_start that fall between @p column_begin inclusive and
 *  @p column_end exclusive. */
NUMKONG_INLINE __mmask16 nk_attention_lanes_sapphireamx_(nk_size_t chunk_start, nk_size_t column_begin,
                                                         nk_size_t column_end) {
    nk_size_t const lanes_begin = column_begin > chunk_start ? column_begin - chunk_start : 0;
    nk_size_t const lanes_end = column_end > chunk_start ? column_end - chunk_start : 0;
    nk_u32_t const below_begin = lanes_begin >= 16 ? 0xFFFFu : (1u << lanes_begin) - 1;
    nk_u32_t const below_end = lanes_end >= 16 ? 0xFFFFu : (1u << lanes_end) - 1;
    return (__mmask16)(below_end & ~below_begin);
}

/** Visible keys of each row in a 32-row query block whose first row sits at @p block_position;
 *  rows past @p block_rows are empty. */
NUMKONG_INLINE void nk_attention_block_ranges_sapphireamx_(                       //
    nk_diagonal_band_t band, nk_i64_t block_position, nk_size_t block_rows,       //
    nk_size_t position_count, nk_size_t *row_key_begin, nk_size_t *row_key_end) { // [32] each
    for (nk_size_t row = 0; row < 32; row++)
        if (row < block_rows)
            nk_diagonal_band_row_range_(band, block_position + (nk_i64_t)row, position_count, &row_key_begin[row],
                                        &row_key_end[row]);
        else row_key_begin[row] = row_key_end[row] = 0;
}

/** One block's visible columns of a panel with @p valid_channels live keys: the whole panel for
 *  every live row of an inside tile, or each row's key range clipped to it where an edge of the
 *  band crosses the tile; rows with nothing there become the empty range <tt>[0, 0)</tt>. */
NUMKONG_INLINE void nk_attention_panel_columns_sapphireamx_(      //
    nk_diagonal_band_coverage_t coverage, nk_size_t block_rows,   //
    nk_size_t const *row_key_begin, nk_size_t const *row_key_end, // [32] absolute keys
    nk_size_t panel_start, nk_size_t valid_channels,              //
    nk_size_t *column_begin, nk_size_t *column_end) {             // [32] panel columns out
    if (coverage == nk_diagonal_band_inside_k) {
        for (nk_size_t row = 0; row < 32; row++)
            column_begin[row] = 0, column_end[row] = row < block_rows ? valid_channels : 0;
        return;
    }
    for (nk_size_t row = 0; row < 32; row++) {
        nk_size_t visible_begin = row_key_begin[row] > panel_start ? row_key_begin[row] - panel_start : 0;
        nk_size_t visible_end = row_key_end[row] > panel_start ? row_key_end[row] - panel_start : 0;
        if (visible_end > valid_channels) visible_end = valid_channels;
        if (visible_begin >= visible_end) visible_begin = visible_end = 0;
        column_begin[row] = visible_begin, column_end[row] = visible_end;
    }
}

/**
 *  @brief Stage 1: Q × Kᵀ for one KV panel with 2×2 register blocking, then the row-max sweep.
 *
 *  Per 32-column pair, scores accumulate in TMM0-3 (two 16-row Q tiles × two 16-column K tiles)
 *  with Q in TMM4/5 and K in TMM6/7 — every loaded tile feeds two MACs. The depth loop covers
 *  @c depth_tiles 32-channel steps (4 for the <tt>depth = 128</tt> hot path). Emits per-row raw (unscaled)
 *  maxima for both 16-row groups over each row's own <tt>[column_begin, column_end)</tt>; a row with no
 *  columns in the panel reports @c NUMKONG_F32_MIN.
 */
NUMKONG_INLINE void nk_attention_score_panel_sapphireamx_(        //
    nk_dots_bf16_a16x32_sapphireamx_t const (*q_tiles)[8],        // [2][depth_tiles] pre-packed Q
    nk_bf16_t const *keys_head_tiles, nk_size_t panel_first_tile, // K tiles, [kv_tile][depth_tile]
    nk_size_t panel_pairs, nk_size_t depth_tiles,                 // panel width / 32, channels / 32
    nk_f32_t *scores_panel, nk_size_t panel_width,                // [32][panel_width]
    nk_size_t const *column_begin, nk_size_t const *column_end,   // [32] visible columns per row
    nk_f32_t (*panel_max)[16]) {                                  // [2][16] raw row maxima out

    int const panel_stride = (int)(panel_width * sizeof(nk_f32_t));
    nk_size_t const k_tile_stride = depth_tiles * 512;
    for (nk_size_t pair = 0; pair < panel_pairs; pair++) {
        nk_bf16_t const *k_tile0 = keys_head_tiles + (panel_first_tile + pair * 2) * k_tile_stride;
        nk_bf16_t const *k_tile1 = k_tile0 + k_tile_stride;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (nk_size_t depth_tile = 0; depth_tile < depth_tiles; depth_tile++) {
            _tile_loadd(4, q_tiles[0][depth_tile].data, 64);
            _tile_loadd(5, q_tiles[1][depth_tile].data, 64);
            _tile_loadd(6, k_tile0 + depth_tile * 512, 64);
            _tile_loadd(7, k_tile1 + depth_tile * 512, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
        _tile_stored(0, scores_panel + pair * 32, panel_stride);
        _tile_stored(1, scores_panel + pair * 32 + 16, panel_stride);
        _tile_stored(2, scores_panel + 16 * panel_width + pair * 32, panel_stride);
        _tile_stored(3, scores_panel + 16 * panel_width + pair * 32 + 16, panel_stride);
    }
    for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++)
        for (nk_size_t row = 0; row < 16; row++) {
            nk_size_t const row_begin = column_begin[row_tile_idx * 16 + row],
                            row_end = column_end[row_tile_idx * 16 + row];
            nk_f32_t const *scores_row = scores_panel + (row_tile_idx * 16 + row) * panel_width;
            __m512 max_f32x16 = _mm512_set1_ps(NUMKONG_F32_MIN);
            nk_size_t channel_idx = row_begin & ~(nk_size_t)15;
            if (channel_idx < row_begin) {
                max_f32x16 = _mm512_mask_max_ps(max_f32x16,
                                                nk_attention_lanes_sapphireamx_(channel_idx, row_begin, row_end),
                                                max_f32x16, _mm512_loadu_ps(scores_row + channel_idx));
                channel_idx += 16;
            }
            for (; channel_idx + 16 <= row_end; channel_idx += 16)
                max_f32x16 = _mm512_max_ps(max_f32x16, _mm512_loadu_ps(scores_row + channel_idx));
            if (channel_idx < row_end)
                max_f32x16 = _mm512_mask_max_ps(max_f32x16,
                                                nk_attention_lanes_sapphireamx_(channel_idx, row_begin, row_end),
                                                max_f32x16, _mm512_loadu_ps(scores_row + channel_idx));
            panel_max[row_tile_idx][row] = nk_reduce_max_f32x16_skylake_(max_f32x16);
        }
}

/**
 *  @brief Stage 2: streaming base-2 softmax over one panel (32 rows).
 *
 *  Row-major single pass: weights = bf16(2^(scores · scale₂ − m₂_row)) with the running sum
 *  in a register — one horizontal reduction per row per panel, no per-block online state.
 *  Columns outside each row's <tt>[column_begin, column_end)</tt> (masked keys and sequence
 *  padding) get zero weights and no sum contribution. @c new_max is the base-2-scaled
 *  running maximum, already merged.
 */
NUMKONG_INLINE void nk_attention_exp_panel_sapphireamx_(        //
    nk_f32_t const *scores_panel, nk_bf16_t *weights_panel,     // [32][panel] each
    nk_size_t panel_columns, nk_size_t panel_width,             //
    nk_size_t const *column_begin, nk_size_t const *column_end, // [32] visible columns per row
    nk_f32_t scale2, nk_f32_t const (*new_max)[16], nk_f32_t (*panel_sums)[16]) {

    __m512 const scale_f32x16 = _mm512_set1_ps(scale2);
    for (nk_size_t row = 0; row < 32; row++) {
        nk_size_t const row_begin = column_begin[row], row_end = column_end[row];
        nk_f32_t const *scores_row = scores_panel + row * panel_width;
        nk_bf16_t *weights_row = weights_panel + row * panel_width;
        __m512 const max_f32x16 = _mm512_set1_ps(new_max[row / 16][row % 16]);
        __m512 sum_f32x16 = _mm512_setzero_ps();
        nk_size_t channel_idx = 0;
        for (; channel_idx + 16 <= row_begin; channel_idx += 16) // zero weights before the row's first key
            _mm256_store_si256((__m256i *)(weights_row + channel_idx), _mm256_setzero_si256());
        if (channel_idx < row_begin) {
            __m512 exp_f32x16 = _mm512_maskz_mov_ps(
                nk_attention_lanes_sapphireamx_(channel_idx, row_begin, row_end),
                nk_exp2_f32x16_skylake_(
                    _mm512_fmsub_ps(_mm512_loadu_ps(scores_row + channel_idx), scale_f32x16, max_f32x16)));
            sum_f32x16 = _mm512_add_ps(sum_f32x16, exp_f32x16);
            _mm256_store_si256((__m256i *)(weights_row + channel_idx),
                               nk_m256i_from_m256bh_(_mm512_cvtneps_pbh(exp_f32x16)));
            channel_idx += 16;
        }
        for (; channel_idx + 16 <= row_end; channel_idx += 16) {
            __m512 exp_f32x16 = nk_exp2_f32x16_skylake_(
                _mm512_fmsub_ps(_mm512_loadu_ps(scores_row + channel_idx), scale_f32x16, max_f32x16));
            sum_f32x16 = _mm512_add_ps(sum_f32x16, exp_f32x16);
            _mm256_store_si256((__m256i *)(weights_row + channel_idx),
                               nk_m256i_from_m256bh_(_mm512_cvtneps_pbh(exp_f32x16)));
        }
        if (channel_idx < row_end) {
            __m512 exp_f32x16 = _mm512_maskz_mov_ps(
                nk_attention_lanes_sapphireamx_(channel_idx, row_begin, row_end),
                nk_exp2_f32x16_skylake_(
                    _mm512_fmsub_ps(_mm512_loadu_ps(scores_row + channel_idx), scale_f32x16, max_f32x16)));
            sum_f32x16 = _mm512_add_ps(sum_f32x16, exp_f32x16);
            _mm256_store_si256((__m256i *)(weights_row + channel_idx),
                               nk_m256i_from_m256bh_(_mm512_cvtneps_pbh(exp_f32x16)));
            channel_idx += 16;
        }
        for (; channel_idx < panel_columns; channel_idx += 16) // zero weights past the row's last key
            _mm256_store_si256((__m256i *)(weights_row + channel_idx), _mm256_setzero_si256());
        panel_sums[row / 16][row % 16] = nk_reduce_add_f32x16_skylake_(sum_f32x16);
    }
}

/**
 *  @brief Stage 3: P × V for one panel with 2×2 register blocking, TMM-resident accumulation.
 *
 *  One sweep over the weight panel per 32-channel slice of the head: TMM0-3 hold (two 16-row P
 *  groups) × (two 16-channel V tiles) across the panel's whole depth, with P in TMM4/5 and V in
 *  TMM6/7 — one tile load per MAC. Each accumulator crosses into the F32 output accumulator once
 *  per panel, fused with the online correction: o_acc = o_acc · correction + o_panel.
 */
NUMKONG_INLINE void nk_attention_weighted_sum_panel_sapphireamx_(  //
    nk_bf16_t const *weights_panel, nk_size_t panel_width,         // [32][panel] BF16
    nk_bf16_t const *values_head_tiles, nk_size_t position_blocks, // V tiles, [depth_tile][position_block]
    nk_size_t panel_first_step, nk_size_t panel_steps,             //
    nk_size_t depth_blocks, nk_size_t output_stride_floats,        // channels / 32, o_acc row stride
    nk_f32_t const (*corrections)[16], nk_f32_t *o_acc) {          // [2][16], [32][o_stride]

    nk_align_(64) nk_f32_t o_panel_tile[16][16];
    int const weights_stride = (int)(panel_width * sizeof(nk_bf16_t));
    for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_blocks; depth_tile_idx++) {
        nk_bf16_t const *v_tile0 = values_head_tiles +
                                   ((depth_tile_idx * 2 + 0) * position_blocks + panel_first_step) * 512;
        nk_bf16_t const *v_tile1 = values_head_tiles +
                                   ((depth_tile_idx * 2 + 1) * position_blocks + panel_first_step) * 512;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (nk_size_t step = 0; step < panel_steps; step++) {
            _tile_loadd(4, weights_panel + step * 32, weights_stride);
            _tile_loadd(5, weights_panel + 16 * panel_width + step * 32, weights_stride);
            _tile_loadd(6, v_tile0 + step * 512, 64);
            _tile_loadd(7, v_tile1 + step * 512, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
        for (nk_size_t tile = 0; tile < 4; tile++) {
            switch (tile) { // `_tile_stored` requires an immediate tile register index
            case 0: _tile_stored(0, o_panel_tile, 64); break;
            case 1: _tile_stored(1, o_panel_tile, 64); break;
            case 2: _tile_stored(2, o_panel_tile, 64); break;
            case 3: _tile_stored(3, o_panel_tile, 64); break;
            }
            nk_size_t const row_tile_idx = tile / 2;
            nk_size_t const channel_start = depth_tile_idx * 32 + (tile % 2) * 16;
            for (nk_size_t row = 0; row < 16; row++) {
                __m512 const correction_f32x16 = _mm512_set1_ps(corrections[row_tile_idx][row]);
                __m512 accumulator_f32x16 = _mm512_load_ps(o_acc + (row_tile_idx * 16 + row) * output_stride_floats +
                                                           channel_start);
                accumulator_f32x16 = _mm512_fmadd_ps(accumulator_f32x16, correction_f32x16,
                                                     _mm512_load_ps(o_panel_tile[row]));
                _mm512_store_ps(o_acc + (row_tile_idx * 16 + row) * output_stride_floats + channel_start,
                                accumulator_f32x16);
            }
        }
    }
}

/** Zeroes the output accumulators once per call: each query block's first panel has correction
 *  2^(−huge) ≈ 0 and finalization re-zeroes consumed rows. Zeroing is load-bearing: the first
 *  panel's correction is exp2 clamped at 2^-125, small but nonzero against garbage stack bits. */
NUMKONG_INLINE void nk_attention_scratch_zero_sapphireamx_(nk_attention_scratch_sapphireamx_t *scratch) {
    __m512 const zero_f32x16 = _mm512_setzero_ps();
    for (nk_size_t row_block_idx = 0; row_block_idx < nk_attention_chunk_sapphireamx_k; row_block_idx++)
        for (nk_size_t i = 0; i < 32 * nk_attention_max_depth_sapphireamx_k; i += 16)
            _mm512_store_ps(&scratch->o_acc[row_block_idx][i], zero_f32x16);
}

/** One chunk of up to 128 query rows whose Q tiles sit gathered in @p scratch: the KV panel sweep,
 *  softmax, P × V and the normalized output store. */
NUMKONG_INLINE void nk_attention_chunk_sapphireamx_(                                            //
    nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,                              //
    nk_bf16_t const *keys_head_tiles, nk_bf16_t const *values_head_tiles,                       //
    nk_size_t head, nk_size_t depth, nk_size_t position_count, nk_size_t position_count_padded, //
    nk_size_t query_first, nk_size_t row_count, nk_i64_t first_position,                        //
    nk_size_t output_stride, nk_f32_t scale2, nk_diagonal_band_t band,                          //
    nk_size_t row_block_start, nk_size_t blocks, nk_attention_scratch_sapphireamx_t *scratch) {

    nk_size_t const panel_width = nk_attention_panel_sapphireamx_k;
    nk_size_t const kv_padded = nk_size_round_up_to_multiple_(position_count, 32);
    nk_size_t const position_blocks = position_count_padded / 32;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32);
    nk_size_t const depth_tiles = depth_padded / 32;
    nk_size_t const output_stride_floats = depth_padded;
    nk_size_t const o_stride_out = output_stride / sizeof(nk_f32_t);

    nk_align_(64) nk_f32_t panel_max[2][16];
    nk_align_(64) nk_f32_t corrections[2][16];
    nk_align_(64) nk_f32_t new_max_arr[2][16];
    nk_align_(64) nk_f32_t panel_sums[2][16];
    nk_size_t row_key_begin[nk_attention_chunk_sapphireamx_k][32], row_key_end[nk_attention_chunk_sapphireamx_k][32];
    nk_size_t column_begin[32], column_end[32];
    __m512 row_max2_f32x16[nk_attention_chunk_sapphireamx_k][2]; // base-2-scaled running maxima
    __m512 row_sum_f32x16[nk_attention_chunk_sapphireamx_k][2];
    __m512 const zero_f32x16 = _mm512_setzero_ps();
    __m512 const scale2_f32x16 = _mm512_set1_ps(scale2);
    nk_size_t const depth_full = depth & ~(nk_size_t)15;
    __mmask16 const dim_tail_m16 = (__mmask16)((1u << (depth - depth_full)) - 1);

    for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++)
        for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
            row_max2_f32x16[row_block_idx][row_tile_idx] = _mm512_set1_ps(NUMKONG_F32_MIN);
            row_sum_f32x16[row_block_idx][row_tile_idx] = _mm512_setzero_ps();
        }
    for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++) {
        nk_size_t const block_first_row = row_block_start + row_block_idx * 32;
        nk_size_t const block_rows = row_count - block_first_row < 32 ? row_count - block_first_row : 32;
        nk_attention_block_ranges_sapphireamx_(band, first_position + (nk_i64_t)block_first_row, block_rows,
                                               position_count, row_key_begin[row_block_idx],
                                               row_key_end[row_block_idx]);
    }

    // Every query block of the chunk consumes each KV panel before the next panel is
    // touched, bounding packed-K/V re-reads to (query_count / 128) sweeps.
    for (nk_size_t panel_start = 0; panel_start < kv_padded; panel_start += panel_width) {
        nk_size_t const panel_columns = (panel_start + panel_width <= kv_padded) ? panel_width
                                                                                 : (kv_padded - panel_start);
        nk_size_t const valid_channels = (panel_start + panel_columns <= position_count)
                                             ? panel_columns
                                             : (position_count - panel_start);

        for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++) {
            nk_size_t const block_first_row = row_block_start + row_block_idx * 32;
            nk_size_t const block_rows = row_count - block_first_row < 32 ? row_count - block_first_row : 32;
            nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_(
                band, first_position + (nk_i64_t)block_first_row, block_rows, panel_start, valid_channels);
            if (coverage == nk_diagonal_band_outside_k) continue; // correction 1, no weights
            nk_attention_panel_columns_sapphireamx_(coverage, block_rows, row_key_begin[row_block_idx],
                                                    row_key_end[row_block_idx], panel_start, valid_channels,
                                                    column_begin, column_end);
            nk_attention_score_panel_sapphireamx_(
                (nk_dots_bf16_a16x32_sapphireamx_t const(*)[8])scratch->q_tiles[row_block_idx], keys_head_tiles,
                panel_start / 16, panel_columns / 32, depth_tiles, scratch->scores_panel, panel_width, column_begin,
                column_end, panel_max);
            for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                __m512 const old_max_f32x16 = row_max2_f32x16[row_block_idx][row_tile_idx];
                __m512 const new_max_f32x16 = _mm512_max_ps(
                    old_max_f32x16, _mm512_mul_ps(_mm512_load_ps(panel_max[row_tile_idx]), scale2_f32x16));
                __m512 const corrections_f32x16 = nk_exp2_f32x16_skylake_(
                    _mm512_sub_ps(old_max_f32x16, new_max_f32x16));
                row_max2_f32x16[row_block_idx][row_tile_idx] = new_max_f32x16;
                _mm512_store_ps(corrections[row_tile_idx], corrections_f32x16);
                _mm512_store_ps(new_max_arr[row_tile_idx], new_max_f32x16);
            }
            nk_attention_exp_panel_sapphireamx_(scratch->scores_panel, scratch->weights_panel, panel_columns,
                                                panel_width, column_begin, column_end, scale2,
                                                (nk_f32_t const(*)[16])new_max_arr, panel_sums);
            for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++)
                row_sum_f32x16[row_block_idx][row_tile_idx] = _mm512_fmadd_ps(
                    row_sum_f32x16[row_block_idx][row_tile_idx], _mm512_load_ps(corrections[row_tile_idx]),
                    _mm512_load_ps(panel_sums[row_tile_idx]));
            nk_attention_weighted_sum_panel_sapphireamx_(
                scratch->weights_panel, panel_width, values_head_tiles, position_blocks, panel_start / 32,
                panel_columns / 32, depth_tiles, output_stride_floats, (nk_f32_t const(*)[16])corrections,
                scratch->o_acc[row_block_idx]);
        }
    }

    for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++)
        for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
            nk_size_t const position_start = row_block_start + row_block_idx * 32 + row_tile_idx * 16;
            if (position_start >= row_count) break;
            nk_size_t const valid_positions = (row_count - position_start >= 16) ? 16 : row_count - position_start;
            nk_align_(64) nk_f32_t row_sums[16], row_maxima2[16];
            _mm512_store_ps(row_sums, row_sum_f32x16[row_block_idx][row_tile_idx]);
            _mm512_store_ps(row_maxima2, row_max2_f32x16[row_block_idx][row_tile_idx]);
            for (nk_size_t row = 0; row < valid_positions; row++) {
                __m512 const inv_sum_f32x16 = _mm512_set1_ps(row_sums[row] > 0 ? 1 / row_sums[row] : 0);
                nk_f32_t const *accumulator_row =
                    &scratch->o_acc[row_block_idx][(row_tile_idx * 16 + row) * output_stride_floats];
                nk_size_t const token = query_first + position_start + row;
                nk_f32_t *output_row = output + token * o_stride_out + head * depth;
                nk_size_t channel_idx = 0;
                for (; channel_idx < depth_full; channel_idx += 16)
                    _mm512_storeu_ps(output_row + channel_idx,
                                     _mm512_mul_ps(_mm512_load_ps(accumulator_row + channel_idx), inv_sum_f32x16));
                if (channel_idx < depth)
                    _mm512_mask_storeu_ps(output_row + channel_idx, dim_tail_m16,
                                          _mm512_mul_ps(_mm512_load_ps(accumulator_row + channel_idx), inv_sum_f32x16));
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head] = nk_attention_log_sum_exp_serial_(row_maxima2[row],
                                                                                              row_sums[row]);
            }
            for (nk_size_t row = 0; row < 16; row++)
                for (nk_size_t channel_idx = 0; channel_idx < output_stride_floats; channel_idx += 16)
                    _mm512_store_ps(
                        &scratch->o_acc[row_block_idx][(row_tile_idx * 16 + row) * output_stride_floats + channel_idx],
                        zero_f32x16);
        }
}

/** Gathers the Q tiles of one chunk's @p blocks row blocks from BF16 queries into @p scratch. */
NUMKONG_INLINE void nk_attention_gather_queries_bf16_sapphireamx_(                           //
    nk_bf16_t const *queries, nk_size_t query_stride, nk_size_t query_first, nk_size_t head, //
    nk_size_t depth, nk_size_t row_count, nk_size_t row_block_start, nk_size_t blocks,       //
    nk_attention_scratch_sapphireamx_t *scratch) {
    nk_size_t const depth_tiles = nk_size_round_up_to_multiple_(depth, 32) / 32;
    for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++)
        for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
            nk_size_t const position_start = row_block_start + row_block_idx * 32 + row_tile_idx * 16;
            nk_size_t const valid_positions = position_start >= row_count          ? 0
                                              : (row_count - position_start >= 16) ? 16
                                                                                   : row_count - position_start;
            for (nk_size_t depth_tile = 0; depth_tile < depth_tiles; depth_tile++) {
                nk_size_t const channel_start = depth_tile * 32;
                nk_size_t const valid_columns = (channel_start + 32 <= depth) ? 32 : depth - channel_start;
                nk_attention_gather_bf16_sapphireamx_(&scratch->q_tiles[row_block_idx][row_tile_idx][depth_tile],
                                                      (char const *)queries +
                                                          (query_first + position_start) * query_stride +
                                                          (head * depth + channel_start) * sizeof(nk_bf16_t),
                                                      query_stride, valid_positions, valid_columns);
            }
        }
}

/** Panel-flash attention for @p row_count BF16 query rows of one segment and head, the first at
 *  band position @p first_position, against that segment's packed KV, chunked over groups of 128
 *  queries to reuse the KV panels. */
NUMKONG_INLINE void nk_attention_task_bf16_sapphireamx_(                                        //
    nk_bf16_t const *queries, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,    //
    nk_bf16_t const *keys_head_tiles, nk_bf16_t const *values_head_tiles,                       //
    nk_size_t head, nk_size_t depth, nk_size_t position_count, nk_size_t position_count_padded, //
    nk_size_t query_first, nk_size_t row_count, nk_i64_t first_position,                        //
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2, nk_diagonal_band_t band,  //
    nk_attention_scratch_sapphireamx_t *scratch) {

    nk_size_t const row_blocks = nk_attention_chunk_sapphireamx_k;
    for (nk_size_t row_block_start = 0; row_block_start < row_count; row_block_start += 32 * row_blocks) {
        nk_size_t const blocks = nk_min_of_two(nk_size_divide_round_up_(row_count - row_block_start, 32), row_blocks);
        nk_attention_gather_queries_bf16_sapphireamx_(queries, query_stride, query_first, head, depth, row_count,
                                                      row_block_start, blocks, scratch);
        nk_attention_chunk_sapphireamx_(output, log_sum_exp, head_count, keys_head_tiles, values_head_tiles, head,
                                        depth, position_count, position_count_padded, query_first, row_count,
                                        first_position, output_stride, scale2, band, row_block_start, blocks, scratch);
    }
}

/** BF16 entry: resolves the task window and per-segment tile bases, then runs tasks. */
NUMKONG_INLINE void nk_attention_packed_bf16_sapphireamx_(                                           //
    nk_bf16_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                           //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale,  //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *tile_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *tiles_base = (char const *)key_value_packed + sizeof(*header) +
                             nk_attention_pack_directory_size_(segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // fold log2e: softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
    if (tasks_begin >= tasks_end) return;

    nk_amx_tile_configure_sapphireamx_();
    nk_attention_scratch_sapphireamx_t scratch;
    nk_attention_scratch_zero_sapphireamx_(&scratch);

    for (nk_size_t head = 0; head < head_count && tasks_begin < tasks_end; head++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head) / head_count;
        for (nk_size_t segment = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment < segment_count && query_offsets[segment] < token_end; segment++) {
            nk_size_t const query_first = query_offsets[segment], query_end = query_offsets[segment + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment];
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
                nk_attention_pack_slot_serial_(key_offsets, segment), 32);
            nk_size_t const bytes_per_head = position_count_padded * depth_padded * sizeof(nk_bf16_t);
            nk_size_t const key_value_head_idx = head / head_group_size;
            nk_bf16_t const *keys_head_tiles = (nk_bf16_t const *)(tiles_base + tile_offsets[segment] +
                                                                   key_value_head_idx * bytes_per_head);
            nk_bf16_t const *values_head_tiles = (nk_bf16_t const *)(tiles_base + tile_offsets[segment] +
                                                                     (key_value_head_count + key_value_head_idx) *
                                                                         bytes_per_head);
            nk_attention_task_bf16_sapphireamx_(
                queries, output, log_sum_exp, head_count, keys_head_tiles, values_head_tiles, head, depth,
                position_count, position_count_padded, query_first + row_begin, row_end - row_begin,
                first_position + (nk_i64_t)row_begin, query_stride, output_stride, scale2, band, &scratch);
        }
    }
    _tile_release();
}

/** Gathers the Q tiles of one chunk's @p blocks row blocks from E4M3 queries into @p scratch. */
NUMKONG_INLINE void nk_attention_gather_queries_e4m3_sapphireamx_(                           //
    nk_e4m3_t const *queries, nk_size_t query_stride, nk_size_t query_first, nk_size_t head, //
    nk_size_t depth, nk_size_t row_count, nk_size_t row_block_start, nk_size_t blocks,       //
    nk_attention_scratch_sapphireamx_t *scratch) {
    nk_size_t const depth_tiles = nk_size_round_up_to_multiple_(depth, 32) / 32;
    for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++)
        for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
            nk_size_t const position_start = row_block_start + row_block_idx * 32 + row_tile_idx * 16;
            nk_size_t const valid_positions = position_start >= row_count          ? 0
                                              : (row_count - position_start >= 16) ? 16
                                                                                   : row_count - position_start;
            for (nk_size_t depth_tile = 0; depth_tile < depth_tiles; depth_tile++) {
                nk_size_t const channel_start = depth_tile * 32;
                nk_size_t const valid_columns = (channel_start + 32 <= depth) ? 32 : depth - channel_start;
                nk_attention_gather_e4m3_sapphireamx_(&scratch->q_tiles[row_block_idx][row_tile_idx][depth_tile],
                                                      (char const *)queries +
                                                          (query_first + position_start) * query_stride +
                                                          (head * depth + channel_start) * sizeof(nk_e4m3_t),
                                                      query_stride, valid_positions, valid_columns);
            }
        }
}

/** Panel-flash attention for @p row_count E4M3 query rows of one segment and head, the first at
 *  band position @p first_position, against that segment's packed KV, chunked over groups of 128
 *  queries to reuse the KV panels. */
NUMKONG_INLINE void nk_attention_task_e4m3_sapphireamx_(                                        //
    nk_e4m3_t const *queries, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,    //
    nk_bf16_t const *keys_head_tiles, nk_bf16_t const *values_head_tiles,                       //
    nk_size_t head, nk_size_t depth, nk_size_t position_count, nk_size_t position_count_padded, //
    nk_size_t query_first, nk_size_t row_count, nk_i64_t first_position,                        //
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2, nk_diagonal_band_t band,  //
    nk_attention_scratch_sapphireamx_t *scratch) {

    nk_size_t const row_blocks = nk_attention_chunk_sapphireamx_k;
    for (nk_size_t row_block_start = 0; row_block_start < row_count; row_block_start += 32 * row_blocks) {
        nk_size_t const blocks = nk_min_of_two(nk_size_divide_round_up_(row_count - row_block_start, 32), row_blocks);
        nk_attention_gather_queries_e4m3_sapphireamx_(queries, query_stride, query_first, head, depth, row_count,
                                                      row_block_start, blocks, scratch);
        nk_attention_chunk_sapphireamx_(output, log_sum_exp, head_count, keys_head_tiles, values_head_tiles, head,
                                        depth, position_count, position_count_padded, query_first, row_count,
                                        first_position, output_stride, scale2, band, row_block_start, blocks, scratch);
    }
}

/** E4M3 entry: resolves the task window and per-segment tile bases, then runs tasks. */
NUMKONG_INLINE void nk_attention_packed_e4m3_sapphireamx_(                                           //
    nk_e4m3_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                           //
    nk_u32_t const *query_offsets, nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale,  //
    nk_diagonal_band_t band, nk_size_t tasks_begin, nk_size_t tasks_end) {

    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *tile_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *tiles_base = (char const *)key_value_packed + sizeof(*header) +
                             nk_attention_pack_directory_size_(segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // fold log2e: softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
    if (tasks_begin >= tasks_end) return;

    nk_amx_tile_configure_sapphireamx_();
    nk_attention_scratch_sapphireamx_t scratch;
    nk_attention_scratch_zero_sapphireamx_(&scratch);

    for (nk_size_t head = 0; head < head_count && tasks_begin < tasks_end; head++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head) / head_count;
        for (nk_size_t segment = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment < segment_count && query_offsets[segment] < token_end; segment++) {
            nk_size_t const query_first = query_offsets[segment], query_end = query_offsets[segment + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment];
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
                nk_attention_pack_slot_serial_(key_offsets, segment), 32);
            nk_size_t const bytes_per_head = position_count_padded * depth_padded * sizeof(nk_bf16_t);
            nk_size_t const key_value_head_idx = head / head_group_size;
            nk_bf16_t const *keys_head_tiles = (nk_bf16_t const *)(tiles_base + tile_offsets[segment] +
                                                                   key_value_head_idx * bytes_per_head);
            nk_bf16_t const *values_head_tiles = (nk_bf16_t const *)(tiles_base + tile_offsets[segment] +
                                                                     (key_value_head_count + key_value_head_idx) *
                                                                         bytes_per_head);
            nk_attention_task_e4m3_sapphireamx_(
                queries, output, log_sum_exp, head_count, keys_head_tiles, values_head_tiles, head, depth,
                position_count, position_count_padded, query_first + row_begin, row_end - row_begin,
                first_position + (nk_i64_t)row_begin, query_stride, output_stride, scale2, band, &scratch);
        }
    }
    _tile_release();
}

/** Per-call I8 scratch: I32 score panel, U8 weight panel, output accumulators, packed Q tiles. */
typedef struct {
    nk_align_(64) nk_i32_t scores_panel[32 * nk_attention_panel_sapphireamx_k];
    nk_align_(64) nk_u8_t weights_panel[32 * nk_attention_panel_sapphireamx_k];
    nk_align_(64) nk_f32_t o_acc[nk_attention_chunk_sapphireamx_k][32 * nk_attention_max_depth_sapphireamx_k];
    nk_dots_i8_a16x64_sapphireamx_t q_tiles[nk_attention_chunk_sapphireamx_k][2][4];
} nk_attention_scratch_i8_sapphireamx_t_;

/**
 *  @brief Stage 1: exact-integer Q × Kᵀ for one KV panel with 2×2 register blocking.
 *
 *  Same tile schedule as the BF16 stage, but TDPBSSD over 64-channel depth steps and an
 *  I32 score panel. The row-max sweep covers only each row's <tt>[column_begin, column_end)</tt>:
 *  U8-quantized weights can round to exact zero, so a zero-score padded or masked column
 *  raising the max could zero out an all-negative row's weight sum entirely.
 */
NUMKONG_INLINE void nk_attention_score_panel_i8_sapphireamx_(   //
    nk_dots_i8_a16x64_sapphireamx_t const (*q_tiles)[4],        // [2][depth_tiles] pre-packed Q
    nk_i8_t const *keys_head_tiles, nk_size_t panel_first_tile, // K tiles, [kv_tile][depth_tile]
    nk_size_t panel_pairs, nk_size_t depth_tiles,               // panel width / 32, channels / 64
    nk_i32_t *scores_panel, nk_size_t panel_width,              // [32][panel_width]
    nk_size_t const *column_begin, nk_size_t const *column_end, // [32] visible columns per row
    nk_i32_t (*panel_max)[16]) {                                // [2][16] raw maxima out

    int const panel_stride = (int)(panel_width * sizeof(nk_i32_t));
    nk_size_t const k_tile_stride = depth_tiles * 1024;
    for (nk_size_t pair = 0; pair < panel_pairs; pair++) {
        nk_i8_t const *k_tile0 = keys_head_tiles + (panel_first_tile + pair * 2) * k_tile_stride;
        nk_i8_t const *k_tile1 = k_tile0 + k_tile_stride;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (nk_size_t depth_tile = 0; depth_tile < depth_tiles; depth_tile++) {
            _tile_loadd(4, q_tiles[0][depth_tile].data, 64);
            _tile_loadd(5, q_tiles[1][depth_tile].data, 64);
            _tile_loadd(6, k_tile0 + depth_tile * 1024, 64);
            _tile_loadd(7, k_tile1 + depth_tile * 1024, 64);
            _tile_dpbssd(0, 4, 6);
            _tile_dpbssd(1, 4, 7);
            _tile_dpbssd(2, 5, 6);
            _tile_dpbssd(3, 5, 7);
        }
        _tile_stored(0, scores_panel + pair * 32, panel_stride);
        _tile_stored(1, scores_panel + pair * 32 + 16, panel_stride);
        _tile_stored(2, scores_panel + 16 * panel_width + pair * 32, panel_stride);
        _tile_stored(3, scores_panel + 16 * panel_width + pair * 32 + 16, panel_stride);
    }
    for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++)
        for (nk_size_t row = 0; row < 16; row++) {
            nk_size_t const row_begin = column_begin[row_tile_idx * 16 + row],
                            row_end = column_end[row_tile_idx * 16 + row];
            nk_i32_t const *scores_row = scores_panel + (row_tile_idx * 16 + row) * panel_width;
            __m512i max_i32x16 = _mm512_set1_epi32(NUMKONG_I32_MIN);
            nk_size_t channel_idx = row_begin & ~(nk_size_t)15;
            if (channel_idx < row_begin) {
                max_i32x16 = _mm512_mask_max_epi32(max_i32x16,
                                                   nk_attention_lanes_sapphireamx_(channel_idx, row_begin, row_end),
                                                   max_i32x16, _mm512_load_si512(scores_row + channel_idx));
                channel_idx += 16;
            }
            for (; channel_idx + 16 <= row_end; channel_idx += 16)
                max_i32x16 = _mm512_max_epi32(max_i32x16, _mm512_load_si512(scores_row + channel_idx));
            if (channel_idx < row_end)
                max_i32x16 = _mm512_mask_max_epi32(max_i32x16,
                                                   nk_attention_lanes_sapphireamx_(channel_idx, row_begin, row_end),
                                                   max_i32x16, _mm512_load_si512(scores_row + channel_idx));
            panel_max[row_tile_idx][row] = _mm512_reduce_max_epi32(max_i32x16);
        }
}

/** Stage 2: streaming base-2 softmax with U8 weight quantization over one panel, entirely
 *  in integer arithmetic: w̃ = iexp2((score − m_row) · scale₂) in Q15, with the running sum
 *  of the quantized weights accumulated in I32 and converted to F32 for the online
 *  correction. The max-scoring position of a non-empty row lands on 255. Columns outside
 *  each row's <tt>[column_begin, column_end)</tt> get zero weights (U8 zero is an exact zero
 *  weight) and no sum contribution. */
NUMKONG_INLINE void nk_attention_exp_panel_i8_sapphireamx_(     //
    nk_i32_t const *scores_panel, nk_u8_t *weights_panel,       // [32][panel] each
    nk_size_t panel_columns, nk_size_t panel_width,             //
    nk_size_t const *column_begin, nk_size_t const *column_end, // [32] visible columns per row
    nk_i32_t scale_fixed, nk_i32_t delta_floor, nk_i32_t const (*new_max)[16], nk_f32_t (*panel_sums)[16]) {

    __m512i const scale_fixed_i32x16 = _mm512_set1_epi32(scale_fixed);
    __m512i const delta_floor_i32x16 = _mm512_set1_epi32(delta_floor);
    for (nk_size_t row = 0; row < 32; row++) {
        nk_size_t const row_begin = column_begin[row], row_end = column_end[row];
        nk_i32_t const *scores_row = scores_panel + row * panel_width;
        nk_u8_t *weights_row = weights_panel + row * panel_width;
        __m512i const new_max_i32x16 = _mm512_set1_epi32(new_max[row / 16][row % 16]);
        __m512i sum_i32x16 = _mm512_setzero_si512();
        nk_size_t channel_idx = 0;
        for (; channel_idx + 16 <= row_begin; channel_idx += 16) // zero weights before the row's first key
            _mm_store_si128((__m128i *)(weights_row + channel_idx), _mm_setzero_si128());
        if (channel_idx < row_begin) {
            __m512i const delta_i32x16 = _mm512_max_epi32(
                _mm512_sub_epi32(_mm512_load_si512(scores_row + channel_idx), new_max_i32x16), delta_floor_i32x16);
            __m512i const weight_i32x16 = _mm512_maskz_mov_epi32(
                nk_attention_lanes_sapphireamx_(channel_idx, row_begin, row_end),
                nk_exp2_u8_i32x16_skylake_(_mm512_mullo_epi32(delta_i32x16, scale_fixed_i32x16)));
            sum_i32x16 = _mm512_add_epi32(sum_i32x16, weight_i32x16);
            _mm_store_si128((__m128i *)(weights_row + channel_idx), _mm512_cvtusepi32_epi8(weight_i32x16));
            channel_idx += 16;
        }
        for (; channel_idx + 16 <= row_end; channel_idx += 16) {
            __m512i const delta_i32x16 = _mm512_max_epi32(
                _mm512_sub_epi32(_mm512_load_si512(scores_row + channel_idx), new_max_i32x16), delta_floor_i32x16);
            __m512i const weight_i32x16 = nk_exp2_u8_i32x16_skylake_(
                _mm512_mullo_epi32(delta_i32x16, scale_fixed_i32x16));
            sum_i32x16 = _mm512_add_epi32(sum_i32x16, weight_i32x16);
            _mm_store_si128((__m128i *)(weights_row + channel_idx), _mm512_cvtusepi32_epi8(weight_i32x16));
        }
        if (channel_idx < row_end) {
            __m512i const delta_i32x16 = _mm512_max_epi32(
                _mm512_sub_epi32(_mm512_load_si512(scores_row + channel_idx), new_max_i32x16), delta_floor_i32x16);
            __m512i const weight_i32x16 = _mm512_maskz_mov_epi32(
                nk_attention_lanes_sapphireamx_(channel_idx, row_begin, row_end),
                nk_exp2_u8_i32x16_skylake_(_mm512_mullo_epi32(delta_i32x16, scale_fixed_i32x16)));
            sum_i32x16 = _mm512_add_epi32(sum_i32x16, weight_i32x16);
            _mm_store_si128((__m128i *)(weights_row + channel_idx), _mm512_cvtusepi32_epi8(weight_i32x16));
            channel_idx += 16;
        }
        for (; channel_idx < panel_columns; channel_idx += 16) // zero weights past the row's last key
            _mm_store_si128((__m128i *)(weights_row + channel_idx), _mm_setzero_si128());
        panel_sums[row / 16][row % 16] = (nk_f32_t)_mm512_reduce_add_epi32(sum_i32x16);
    }
}

/**
 *  @brief Stage 3: P × V for one panel via TDPBUSD (U8 weights × I8 values → I32).
 *
 *  Same 2×2 schedule as the BF16 stage over 64-position depth steps: TMM0-3 stay
 *  TMM-resident across the panel, then each I32 accumulator converts to F32 once and
 *  fuses with the online correction: o_acc = o_acc · correction + o_panel.
 */
NUMKONG_INLINE void nk_attention_weighted_sum_panel_i8_sapphireamx_( //
    nk_u8_t const *weights_panel, nk_size_t panel_width,             // [32][panel] U8
    nk_i8_t const *values_head_tiles, nk_size_t position_blocks,     // V tiles, [depth_tile][position_block]
    nk_size_t panel_first_step, nk_size_t panel_steps,               // in 64-position units
    nk_size_t depth_blocks, nk_size_t output_stride_floats,          // channels / 32, o_acc row stride
    nk_f32_t const (*corrections)[16], nk_f32_t *o_acc) {            // [2][16], [32][o_stride]

    nk_align_(64) nk_i32_t o_panel_tile[16][16];
    int const weights_stride = (int)panel_width;
    for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_blocks; depth_tile_idx++) {
        nk_i8_t const *v_tile0 = values_head_tiles +
                                 ((depth_tile_idx * 2 + 0) * position_blocks + panel_first_step) * 1024;
        nk_i8_t const *v_tile1 = values_head_tiles +
                                 ((depth_tile_idx * 2 + 1) * position_blocks + panel_first_step) * 1024;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (nk_size_t step = 0; step < panel_steps; step++) {
            _tile_loadd(4, weights_panel + step * 64, weights_stride);
            _tile_loadd(5, weights_panel + 16 * panel_width + step * 64, weights_stride);
            _tile_loadd(6, v_tile0 + step * 1024, 64);
            _tile_loadd(7, v_tile1 + step * 1024, 64);
            _tile_dpbusd(0, 4, 6);
            _tile_dpbusd(1, 4, 7);
            _tile_dpbusd(2, 5, 6);
            _tile_dpbusd(3, 5, 7);
        }
        for (nk_size_t tile = 0; tile < 4; tile++) {
            switch (tile) { // `_tile_stored` requires an immediate tile register index
            case 0: _tile_stored(0, o_panel_tile, 64); break;
            case 1: _tile_stored(1, o_panel_tile, 64); break;
            case 2: _tile_stored(2, o_panel_tile, 64); break;
            case 3: _tile_stored(3, o_panel_tile, 64); break;
            }
            nk_size_t const row_tile_idx = tile / 2;
            nk_size_t const channel_start = depth_tile_idx * 32 + (tile % 2) * 16;
            for (nk_size_t row = 0; row < 16; row++) {
                __m512 const correction_f32x16 = _mm512_set1_ps(corrections[row_tile_idx][row]);
                __m512 accumulator_f32x16 = _mm512_load_ps(o_acc + (row_tile_idx * 16 + row) * output_stride_floats +
                                                           channel_start);
                accumulator_f32x16 = _mm512_fmadd_ps(accumulator_f32x16, correction_f32x16,
                                                     _mm512_cvtepi32_ps(_mm512_load_si512(o_panel_tile[row])));
                _mm512_store_ps(o_acc + (row_tile_idx * 16 + row) * output_stride_floats + channel_start,
                                accumulator_f32x16);
            }
        }
    }
}

/** I8 panel-flash attention for @p row_count query rows of one segment and head, the first at band
 *  position @p first_position, with U8-quantized weights. Panel-local quantization against the
 *  running maximum differs from the serial reference's global-max quantization by design; both
 *  normalize the 255 away. */
NUMKONG_INLINE void nk_attention_task_i8_sapphireamx_(                                          //
    nk_i8_t const *queries, nk_f32_t *output, nk_f32_t *log_sum_exp, nk_size_t head_count,      //
    nk_i8_t const *keys_head_tiles, nk_i8_t const *values_head_tiles,                           //
    nk_size_t head, nk_size_t depth, nk_size_t position_count, nk_size_t position_count_padded, //
    nk_size_t query_first, nk_size_t row_count, nk_i64_t first_position,                        //
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale2, nk_diagonal_band_t band,  //
    nk_attention_scratch_i8_sapphireamx_t_ *scratch) {

    nk_size_t const panel_width = nk_attention_panel_sapphireamx_k;
    nk_size_t const row_blocks = nk_attention_chunk_sapphireamx_k;
    nk_size_t const kv_padded = nk_size_round_up_to_multiple_(position_count, 64);
    nk_size_t const position_blocks = position_count_padded / 64;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 64);
    nk_size_t const depth_tiles = depth_padded / 64;
    nk_size_t const depth_blocks = depth_padded / 32;
    nk_size_t const output_stride_floats = depth_padded;
    nk_size_t const o_stride_out = output_stride / sizeof(nk_f32_t);

    nk_align_(64) nk_i32_t panel_max[2][16];
    nk_align_(64) nk_f32_t corrections[2][16];
    nk_align_(64) nk_i32_t new_max_arr[2][16];
    nk_align_(64) nk_f32_t panel_sums[2][16];
    nk_size_t row_key_begin[nk_attention_chunk_sapphireamx_k][32], row_key_end[nk_attention_chunk_sapphireamx_k][32];
    nk_size_t column_begin[32], column_end[32];
    __m512i row_max_i32x16[nk_attention_chunk_sapphireamx_k][2]; // raw integer running maxima
    __m512 row_sum_f32x16[nk_attention_chunk_sapphireamx_k][2];
    __m512 const zero_f32x16 = _mm512_setzero_ps();
    nk_i32_t const scale_fixed = (nk_i32_t)(scale2 * 32768.0f + 0.5f); // Q15 scale for the integer exponential
    nk_i32_t const delta_floor = // the score delta below which every weight quantizes to zero (2^t · 255 + 0.5 < 1)
        scale_fixed > 0 ? -(nk_i32_t)((10u << 15) / (nk_u32_t)scale_fixed) - 1 : 0;
    nk_size_t const depth_full = depth & ~(nk_size_t)15;
    __mmask16 const dim_tail_m16 = (__mmask16)((1u << (depth - depth_full)) - 1);

    for (nk_size_t row_block_start = 0; row_block_start < row_count; row_block_start += 32 * row_blocks) {
        nk_size_t const blocks = nk_min_of_two(nk_size_divide_round_up_(row_count - row_block_start, 32), row_blocks);
        for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++)
            for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                nk_size_t const position_start = row_block_start + row_block_idx * 32 + row_tile_idx * 16;
                nk_size_t const valid_positions = position_start >= row_count          ? 0
                                                  : (row_count - position_start >= 16) ? 16
                                                                                       : row_count - position_start;
                for (nk_size_t depth_tile = 0; depth_tile < depth_tiles; depth_tile++) {
                    nk_size_t const channel_start = depth_tile * 64;
                    nk_size_t const valid_columns = (channel_start + 64 <= depth) ? 64 : depth - channel_start;
                    nk_dots_i8_load_a_sapphireamx_(
                        &scratch->q_tiles[row_block_idx][row_tile_idx][depth_tile],
                        (nk_i8_t const *)((char const *)queries + (query_first + position_start) * query_stride) +
                            head * depth + channel_start,
                        query_stride, valid_positions, valid_columns);
                }
                row_max_i32x16[row_block_idx][row_tile_idx] = _mm512_set1_epi32(NUMKONG_I32_MIN);
                row_sum_f32x16[row_block_idx][row_tile_idx] = _mm512_setzero_ps();
            }
        for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++) {
            nk_size_t const block_first_row = row_block_start + row_block_idx * 32;
            nk_size_t const block_rows = row_count - block_first_row < 32 ? row_count - block_first_row : 32;
            nk_attention_block_ranges_sapphireamx_(band, first_position + (nk_i64_t)block_first_row, block_rows,
                                                   position_count, row_key_begin[row_block_idx],
                                                   row_key_end[row_block_idx]);
        }

        // Every query block of the chunk consumes each KV panel before the next panel is
        // touched, bounding packed-K/V re-reads to (query_count / 128) sweeps.
        for (nk_size_t panel_start = 0; panel_start < kv_padded; panel_start += panel_width) {
            nk_size_t const panel_columns = (panel_start + panel_width <= kv_padded) ? panel_width
                                                                                     : (kv_padded - panel_start);
            nk_size_t const valid_channels = (panel_start + panel_columns <= position_count)
                                                 ? panel_columns
                                                 : (position_count - panel_start);

            for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++) {
                nk_size_t const block_first_row = row_block_start + row_block_idx * 32;
                nk_size_t const block_rows = row_count - block_first_row < 32 ? row_count - block_first_row : 32;
                nk_diagonal_band_coverage_t const coverage = nk_diagonal_band_tile_coverage_(
                    band, first_position + (nk_i64_t)block_first_row, block_rows, panel_start, valid_channels);
                if (coverage == nk_diagonal_band_outside_k) continue; // correction 1, no weights
                nk_attention_panel_columns_sapphireamx_(coverage, block_rows, row_key_begin[row_block_idx],
                                                        row_key_end[row_block_idx], panel_start, valid_channels,
                                                        column_begin, column_end);
                nk_attention_score_panel_i8_sapphireamx_(
                    (nk_dots_i8_a16x64_sapphireamx_t const(*)[4])scratch->q_tiles[row_block_idx], keys_head_tiles,
                    panel_start / 16, panel_columns / 32, depth_tiles, scratch->scores_panel, panel_width, column_begin,
                    column_end, panel_max);
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                    __m512i const old_max_i32x16 = row_max_i32x16[row_block_idx][row_tile_idx];
                    __m512i const new_max_i32x16 = _mm512_max_epi32(old_max_i32x16,
                                                                    _mm512_load_si512(panel_max[row_tile_idx]));
                    __m512 const corrections_f32x16 = nk_exp2_f32x16_skylake_(_mm512_mul_ps(
                        _mm512_sub_ps(_mm512_cvtepi32_ps(old_max_i32x16), _mm512_cvtepi32_ps(new_max_i32x16)),
                        _mm512_set1_ps(scale2)));
                    row_max_i32x16[row_block_idx][row_tile_idx] = new_max_i32x16;
                    _mm512_store_ps(corrections[row_tile_idx], corrections_f32x16);
                    _mm512_store_si512(new_max_arr[row_tile_idx], new_max_i32x16);
                }
                nk_attention_exp_panel_i8_sapphireamx_(scratch->scores_panel, scratch->weights_panel, panel_columns,
                                                       panel_width, column_begin, column_end, scale_fixed, delta_floor,
                                                       (nk_i32_t const(*)[16])new_max_arr, panel_sums);
                for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++)
                    row_sum_f32x16[row_block_idx][row_tile_idx] = _mm512_fmadd_ps(
                        row_sum_f32x16[row_block_idx][row_tile_idx], _mm512_load_ps(corrections[row_tile_idx]),
                        _mm512_load_ps(panel_sums[row_tile_idx]));
                nk_attention_weighted_sum_panel_i8_sapphireamx_(
                    scratch->weights_panel, panel_width, values_head_tiles, position_blocks, panel_start / 64,
                    panel_columns / 64, depth_blocks, output_stride_floats, (nk_f32_t const(*)[16])corrections,
                    scratch->o_acc[row_block_idx]);
            }
        }

        for (nk_size_t row_block_idx = 0; row_block_idx < blocks; row_block_idx++)
            for (nk_size_t row_tile_idx = 0; row_tile_idx < 2; row_tile_idx++) {
                nk_size_t const position_start = row_block_start + row_block_idx * 32 + row_tile_idx * 16;
                nk_size_t const valid_positions = position_start >= row_count          ? 0
                                                  : (row_count - position_start >= 16) ? 16
                                                                                       : row_count - position_start;
                if (!valid_positions) continue; // flat bound replaces the mid-nest `break`
                nk_align_(64) nk_f32_t row_sums[16];
                nk_align_(64) nk_i32_t row_maxima[16];
                _mm512_store_ps(row_sums, row_sum_f32x16[row_block_idx][row_tile_idx]);
                _mm512_store_si512(row_maxima, row_max_i32x16[row_block_idx][row_tile_idx]);
                for (nk_size_t row = 0; row < valid_positions; row++) {
                    __m512 const inv_sum_f32x16 = _mm512_set1_ps(row_sums[row] > 0 ? 1 / row_sums[row] : 0);
                    nk_f32_t const *accumulator_row =
                        &scratch->o_acc[row_block_idx][(row_tile_idx * 16 + row) * output_stride_floats];
                    nk_size_t const token = query_first + position_start + row;
                    nk_f32_t *output_row = output + token * o_stride_out + head * depth;
                    nk_size_t channel_idx = 0;
                    for (; channel_idx < depth_full; channel_idx += 16)
                        _mm512_storeu_ps(output_row + channel_idx,
                                         _mm512_mul_ps(_mm512_load_ps(accumulator_row + channel_idx), inv_sum_f32x16));
                    if (channel_idx < depth)
                        _mm512_mask_storeu_ps(
                            output_row + channel_idx, dim_tail_m16,
                            _mm512_mul_ps(_mm512_load_ps(accumulator_row + channel_idx), inv_sum_f32x16));
                    if (log_sum_exp)
                        log_sum_exp[token * head_count + head] = nk_attention_log_sum_exp_serial_(
                            (nk_f32_t)row_maxima[row] * scale2, row_sums[row] / 255.0f);
                }
                for (nk_size_t row = 0; row < 16; row++)
                    for (nk_size_t channel_idx = 0; channel_idx < output_stride_floats; channel_idx += 16)
                        _mm512_store_ps(&scratch->o_acc[row_block_idx]
                                                       [(row_tile_idx * 16 + row) * output_stride_floats + channel_idx],
                                        zero_f32x16);
            }
    }
}

/** Shared I8 entry: resolves the task window and per-segment tile bases, then runs tasks. */
NUMKONG_INLINE void nk_attention_packed_i8_sapphireamx_(                                           //
    nk_i8_t const *queries, void const *key_value_packed, nk_f32_t *output, nk_f32_t *log_sum_exp, //
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth,                         //
    nk_u32_t const *query_offsets,                                                                 //
    nk_size_t query_stride, nk_size_t output_stride, nk_f32_t scale, nk_diagonal_band_t band,      //
    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_assert_(header->depth == depth && header->key_value_head_count == key_value_head_count &&
               key_value_head_count != 0 && head_count % key_value_head_count == 0);
    nk_size_t const segment_count = header->segments;
    nk_u64_t const *tile_offsets = nk_attention_packed_payload_offsets_(key_value_packed);
    nk_u32_t const *key_offsets = nk_attention_packed_key_offsets_(key_value_packed, segment_count);
    nk_u32_t const *key_lengths = nk_attention_packed_key_lengths_(key_value_packed, segment_count);
    char const *tiles_base = (char const *)key_value_packed + sizeof(*header) +
                             nk_attention_pack_directory_size_(segment_count);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 64);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // fold log2e: softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;
    if (tasks_begin >= tasks_end) return;

    nk_amx_tile_configure_sapphireamx_();
    nk_attention_scratch_i8_sapphireamx_t_ scratch;
    // Zero once per call: each query block's first panel has correction 2^(−huge) ≈ 0 and
    // finalization re-zeroes consumed rows. Zeroing is load-bearing: the first panel's
    // correction is exp2 clamped at 2^-125 — small, but nonzero against garbage stack bits.

    __m512 const zero_f32x16 = _mm512_setzero_ps();
    for (nk_size_t row_block_idx = 0; row_block_idx < nk_attention_chunk_sapphireamx_k; row_block_idx++)
        for (nk_size_t i = 0; i < 32 * nk_attention_max_depth_sapphireamx_k; i += 16)
            _mm512_store_ps(&scratch.o_acc[row_block_idx][i], zero_f32x16);

    for (nk_size_t head = 0; head < head_count && tasks_begin < tasks_end; head++) {
        nk_size_t const token_first = (tasks_begin + head_count - 1 - head) / head_count;
        nk_size_t const token_end = (tasks_end + head_count - 1 - head) / head_count;
        for (nk_size_t segment = nk_attention_segment_of_serial_(query_offsets, segment_count, token_first);
             segment < segment_count && query_offsets[segment] < token_end; segment++) {
            nk_size_t const query_first = query_offsets[segment], query_end = query_offsets[segment + 1];
            nk_size_t const row_begin = token_first > query_first ? token_first - query_first : 0;
            nk_size_t const row_end = (token_end < query_end ? token_end : query_end) - query_first;
            if (row_begin >= row_end) continue;
            nk_size_t const position_count = key_lengths[segment];
            nk_i64_t const first_position = nk_attention_first_position_serial_(query_end - query_first,
                                                                                position_count);
            nk_size_t const position_count_padded = nk_size_round_up_to_multiple_(
                nk_attention_pack_slot_serial_(key_offsets, segment), 64);
            nk_size_t const bytes_per_head = position_count_padded * depth_padded;
            nk_size_t const key_value_head_idx = head / head_group_size;
            nk_i8_t const *keys_head_tiles = (nk_i8_t const *)(tiles_base + tile_offsets[segment] +
                                                               key_value_head_idx * bytes_per_head);
            nk_i8_t const *values_head_tiles = (nk_i8_t const *)(tiles_base + tile_offsets[segment] +
                                                                 (key_value_head_count + key_value_head_idx) *
                                                                     bytes_per_head);
            nk_attention_task_i8_sapphireamx_(
                queries, output, log_sum_exp, head_count, keys_head_tiles, values_head_tiles, head, depth,
                position_count, position_count_padded, query_first + row_begin, row_end - row_begin,
                first_position + (nk_i64_t)row_begin, query_stride, output_stride, scale2, band, &scratch);
        }
    }
    _tile_release();
}

#if NUMKONG_TARGET_SAPPHIREAMX
#if NUMKONG_FAMILY_ATTENTION

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    *bytes = nk_attention_pack_size_sapphireamx_(key_value_head_count, depth, token_count, segment_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_sapphireamx(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_sapphireamx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_bf16_t const *keys, nk_size_t key_stride, nk_bf16_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sapphireamx_k)
        nk_attention_pack_bf16_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_sapphireamx_k);
    else
        nk_attention_pack_sapphireamx_(keys, values, sizeof(nk_bf16_t), key_value_head_count, depth, key_offsets,
                                       key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_bf16_t const *keys, nk_size_t key_stride,
                                                             nk_bf16_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_sapphireamx_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sapphireamx_k)
        nk_attention_append_bf16_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_sapphireamx_(keys, values, sizeof(nk_bf16_t), append_counts, key_stride, value_stride,
                                         key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_sapphireamx(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_sapphireamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_sapphireamx_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sapphireamx_k)
        nk_attention_packed_bf16_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
    else
        nk_attention_packed_bf16_sapphireamx_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                                nk_size_t token_count, nk_size_t segment_count,
                                                                nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    *bytes = nk_attention_pack_size_sapphireamx_(key_value_head_count, depth, token_count, segment_count);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_sapphireamx(void const *key_value_packed,
                                                                   nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                   nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                   nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_sapphireamx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_e4m3_t const *keys, nk_size_t key_stride, nk_e4m3_t const *values,
    nk_size_t value_stride, void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sapphireamx_k)
        nk_attention_pack_e4m3_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths,
                                       segment_count, key_stride, value_stride, key_value_packed, tasks_begin,
                                       tasks_end, nk_cap_sapphireamx_k);
    else
        nk_attention_pack_sapphireamx_(keys, values, sizeof(nk_e4m3_t), key_value_head_count, depth, key_offsets,
                                       key_lengths, segment_count, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                             nk_u32_t const *append_counts, nk_size_t segment_count,
                                                             nk_e4m3_t const *keys, nk_size_t key_stride,
                                                             nk_e4m3_t const *values, nk_size_t value_stride,
                                                             void *key_value_packed, nk_size_t tasks_begin,
                                                             nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_sapphireamx_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sapphireamx_k)
        nk_attention_append_e4m3_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                         tasks_begin, tasks_end);
    else
        nk_attention_append_sapphireamx_(keys, values, sizeof(nk_e4m3_t), append_counts, key_stride, value_stride,
                                         key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_sapphireamx(nk_size_t head_count,
                                                                       nk_size_t key_value_head_count, nk_size_t depth,
                                                                       nk_size_t query_token_count,
                                                                       nk_size_t keys_before, nk_size_t keys_after,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_sapphireamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_sapphireamx_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sapphireamx_k)
        nk_attention_packed_e4m3_serial_(queries, key_value_packed, output, log_sum_exp, head_count,
                                         key_value_head_count, depth, query_offsets, query_stride, output_stride, scale,
                                         band, tasks_begin, tasks_end);
    else
        nk_attention_packed_e4m3_sapphireamx_(queries, key_value_packed, output, log_sum_exp, head_count,
                                              key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                              scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_i8_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                              nk_size_t token_count, nk_size_t segment_count,
                                                              nk_size_t *bytes) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    *bytes = depth > nk_attention_max_depth_sapphireamx_k
                 ? nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, depth)
                 : nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 64,
                                            nk_size_round_up_to_multiple_(depth, 64));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_shape_i8_sapphireamx(void const *key_value_packed,
                                                                 nk_size_t *key_value_head_count, nk_size_t *depth,
                                                                 nk_size_t *segments, nk_u32_t const **key_offsets,
                                                                 nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_i8_sapphireamx(
    nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *key_offsets, nk_u32_t const *key_lengths,
    nk_size_t segment_count, nk_i8_t const *keys, nk_size_t key_stride, nk_i8_t const *values, nk_size_t value_stride,
    void *key_value_packed, nk_size_t tasks_begin, nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_pack_validate_(key_value_head_count, depth, key_offsets, key_lengths,
                                                               segment_count);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sapphireamx_k) {
        nk_attention_pack_i8_serial_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                     key_stride, value_stride, key_value_packed, tasks_begin, tasks_end,
                                     nk_cap_sapphireamx_k);
        return nk_success_k;
    }
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 64);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 64, depth_padded, nk_cap_sapphireamx_k);
    nk_byte_t *tiles_base = (nk_byte_t *)key_value_packed + sizeof(nk_attention_packed_header_t) +
                            nk_attention_pack_directory_size_(segment_count);

    nk_size_t const total_tasks = segment_count * key_value_head_count;
    if (tasks_begin >= total_tasks) return nk_success_k;
    if (tasks_end > total_tasks) tasks_end = total_tasks;

    nk_size_t tile_segment = 0;
    nk_u64_t tile_offset = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_size_t const segment_idx = task_idx / key_value_head_count,
                        key_value_head_idx = task_idx % key_value_head_count;
        for (; tile_segment < segment_idx; tile_segment++)
            tile_offset += nk_attention_pack_segment_bytes_serial_(
                nk_attention_pack_slot_serial_(key_offsets, tile_segment), key_value_head_count, 64, depth_padded);
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const position_blocks = nk_size_divide_round_up_(
            nk_attention_pack_slot_serial_(key_offsets, segment_idx), 64);
        nk_size_t const bytes_per_head = position_blocks * 64 * depth_padded;
        nk_i8_t *keys_head_tiles = (nk_i8_t *)(tiles_base + tile_offset + key_value_head_idx * bytes_per_head);
        nk_i8_t *values_head_tiles = (nk_i8_t *)(tiles_base + tile_offset +
                                                 (key_value_head_count + key_value_head_idx) * bytes_per_head);
        nk_attention_pack_rows_i8_sapphireamx_(
            (nk_i8_t const *)((nk_byte_t const *)keys + key_offsets[segment_idx] * key_stride) +
                key_value_head_idx * depth,
            key_stride,
            (nk_i8_t const *)((nk_byte_t const *)values + key_offsets[segment_idx] * value_stride) +
                key_value_head_idx * depth,
            value_stride, depth, 0, position_count, position_blocks, keys_head_tiles, values_head_tiles);
        nk_attention_pack_zero_rows_serial_(keys_head_tiles, nk_size_divide_round_up_(position_count, 16),
                                            position_blocks * 4, 16 * depth_padded);
        for (nk_size_t depth_tile_idx = 0; depth_tile_idx < depth_padded / 16; depth_tile_idx++)
            nk_attention_pack_zero_rows_serial_(values_head_tiles + depth_tile_idx * position_blocks * 1024,
                                                nk_size_divide_round_up_(position_count, 64), position_blocks, 1024);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_i8_sapphireamx(nk_size_t key_value_head_count, nk_size_t depth,
                                                           nk_u32_t const *append_counts, nk_size_t segment_count,
                                                           nk_i8_t const *keys, nk_size_t key_stride,
                                                           nk_i8_t const *values, nk_size_t value_stride,
                                                           void *key_value_packed, nk_size_t tasks_begin,
                                                           nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(
        key_value_packed, key_value_head_count, depth, segment_count, tasks_begin, tasks_end, nk_cap_sapphireamx_k);
    if (validation != nk_success_k) return validation;
    if (depth > nk_attention_max_depth_sapphireamx_k)
        nk_attention_append_i8_serial_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                       tasks_begin, tasks_end);
    else
        nk_attention_append_i8_sapphireamx_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                            tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_i8_sapphireamx(nk_size_t head_count,
                                                                     nk_size_t key_value_head_count, nk_size_t depth,
                                                                     nk_size_t query_token_count, nk_size_t keys_before,
                                                                     nk_size_t keys_after, nk_workspace_t *workspace,
                                                                     nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_i8_sapphireamx(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_i8_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(key_value_packed, nk_cap_sapphireamx_k, head_count,
                                                              key_value_head_count, depth, query_offsets,
                                                              query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    if (depth > nk_attention_max_depth_sapphireamx_k)
        nk_attention_packed_i8_serial_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                       depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                       tasks_end);
    else
        nk_attention_packed_i8_sapphireamx_(queries, key_value_packed, output, log_sum_exp, head_count,
                                            key_value_head_count, depth, query_offsets, query_stride, output_stride,
                                            scale, band, tasks_begin, tasks_end);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_SAPPHIREAMX

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_SAPPHIREAMX_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_ATTENTION_SAPPHIREAMX_H
