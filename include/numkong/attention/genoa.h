/**
 *  @file include/numkong/attention/genoa.h
 *  @author Ash Vardanian
 *  @date July 6, 2026
 *  @brief Ragged attention for AVX-512 BF16-capable Genoa generation CPUs.
 *
 *  @sa c/numkong/attention.h
 *
 *  Backend for AVX512_BF16 machines without AMX: scores accumulate with @c vdpbf16ps straight from
 *  BF16 planes, doubling the per-instruction throughput over the widened-F32 Skylake kernels while
 *  halving the packed-KV footprint. The panel structure, online correction, and the base-2 softmax
 *  polynomial are shared with the rest of the family; the softmax and weighted-sum stages reuse the
 *  Skylake helpers — Genoa always implies the Skylake feature set, matching <tt>dots/genoa.h</tt>.
 *
 *  Packed payload per segment: K planes then V planes, <tt>[key_value_head][position][channel]</tt> in
 *  BF16 with channels zero-padded to a multiple of 32 — @c vdpbf16ps consumes value pairs, so
 *  full-width loops need no masks. Each plane spans the segment's slot with zero rows past its
 *  keys, which appends fill in place. E4M3 widens to BF16 during packing and Q staging via the Ice
 *  Lake converters, exactly like <tt>dots/genoa.h</tt>. Heads deeper than 256 channels narrow the query
 *  and accumulate scores in 256-channel chunks; the output accumulates in place.
 */
#ifndef NUMKONG_ATTENTION_GENOA_H
#define NUMKONG_ATTENTION_GENOA_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_GENOA_

#include "numkong/attention/serial.h" // `nk_attention_packed_header_t`
#include "numkong/attention/skylake.h" // `nk_attention_softmax_panel_skylake_`; Genoa implies Skylake
#include "numkong/cast/icelake.h"      // `nk_load_e4m3x32_to_bf16x32_icelake_`
#include "numkong/cast/skylake.h"      // `nk_bf16x16_to_f32x16_skylake_`
#include "numkong/reduce/skylake.h"    // `nk_reduce_add_f32x16_skylake_`, `nk_reduce_max_f32x16_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512bf16", "f16c", "fma", "bmi", "bmi2")
#endif

enum {

    /** KV panel width in positions; the F32 score row (2 KB) stays L1-resident. */
    nk_attention_panel_genoa_k = 512,

    /** Channels of the query row narrowed at once; deeper heads accumulate scores across chunks. */
    nk_attention_depth_chunk_genoa_k = 256,

    /** Query rows of a backward block, two registers of F32 lanes in every Sᵀ and dPᵀ tile. */
    nk_attention_backward_rows_genoa_k = 32,

    /** Keys of a backward register tile, the four KV rows in flight of the forward score core. */
    nk_attention_backward_keys_genoa_k = 4,
};

/** Converts @p count contiguous elements to BF16 at @p destination, zero-filling to @p padded. */
NUMKONG_INLINE void nk_attention_narrow_bf16_genoa_(void const *source, nk_bf16_t *destination, nk_size_t count,
                                                    nk_size_t padded) {
    nk_b512_vec_t chunk_vec;
    for (nk_size_t channel_idx = 0; channel_idx < padded; channel_idx += 32) {
        nk_size_t const chunk = channel_idx < count ? (count - channel_idx < 32 ? count - channel_idx : 32) : 0;
        nk_partial_load_b16x32_skylake_((nk_bf16_t const *)source + channel_idx, &chunk_vec, chunk);
        _mm512_storeu_si512(destination + channel_idx, chunk_vec.zmm);
    }
}

NUMKONG_INLINE void nk_attention_narrow_e4m3_genoa_(void const *source, nk_bf16_t *destination, nk_size_t count,
                                                    nk_size_t padded) {
    nk_b512_vec_t converted_vec;
    for (nk_size_t channel_idx = 0; channel_idx < padded; channel_idx += 32) {
        nk_size_t const chunk = channel_idx < count ? (count - channel_idx < 32 ? count - channel_idx : 32) : 0;
        nk_partial_load_e4m3x32_to_bf16x32_icelake_((char const *)source + channel_idx, &converted_vec, chunk);
        _mm512_storeu_si512(destination + channel_idx, converted_vec.zmm);
    }
}

/** Bytes of a pack of BF16 planes. */
NUMKONG_INLINE nk_size_t nk_attention_pack_size_genoa_(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_size_t token_count, nk_size_t segment_count) {
    nk_size_t const unit_bytes = nk_size_round_up_to_multiple_(depth, 32) * sizeof(nk_bf16_t);
    return nk_attention_pack_bound_(key_value_head_count, token_count, segment_count, 1, unit_bytes);
}

/** Scratch of one BF16 backward block of @c rows rows at @c depth_padded channels, a multiple of
 *  32: Q and dO rows, their channel-pair transposes and row pairs, which @c vdpbf16ps and AMX B
 *  tiles read as they stand, and per-row values, with each row's O in the caller's stack array. */
typedef struct {
    nk_bf16_t *query_rows, *gradient_rows;
    nk_u32_t *queries_transposed, *gradients_transposed;
    nk_u32_t *query_pairs, *gradient_pairs;
    nk_f32_t *log_sum_exp2, *row_dots;
    nk_i32_t *visible_begin, *visible_end;
    nk_f32_t const **output_rows;
    nk_size_t rows, depth_padded;
} nk_attention_backward_block_bf16_genoa_t;

NUMKONG_INLINE nk_size_t nk_attention_backward_block_bytes_bf16_genoa_(nk_size_t rows, nk_size_t depth_padded) {
    return 6 * rows * depth_padded * sizeof(nk_bf16_t) + 4 * rows * sizeof(nk_f32_t);
}

NUMKONG_INLINE nk_attention_backward_block_bf16_genoa_t nk_attention_backward_block_bf16_genoa_(
    nk_byte_t *scratch, nk_size_t rows, nk_size_t depth_padded, nk_f32_t const **output_rows) {
    nk_attention_backward_block_bf16_genoa_t block;
    nk_size_t const plane_values = rows * depth_padded;
    block.query_rows = (nk_bf16_t *)scratch, block.gradient_rows = block.query_rows + plane_values;
    nk_u32_t *pairs = (nk_u32_t *)(block.gradient_rows + plane_values);
    block.queries_transposed = pairs, block.gradients_transposed = pairs + plane_values / 2;
    block.query_pairs = pairs + plane_values, block.gradient_pairs = pairs + plane_values * 3 / 2;
    block.log_sum_exp2 = (nk_f32_t *)(pairs + plane_values * 2);
    block.row_dots = block.log_sum_exp2 + rows;
    block.visible_begin = (nk_i32_t *)(block.row_dots + rows);
    block.visible_end = block.visible_begin + rows;
    block.output_rows = output_rows;
    block.rows = rows, block.depth_padded = depth_padded;
    return block;
}

/** Interleaves two rows of 32 BF16 channels into 32 dwords of row pairs, channel by channel. */
NUMKONG_INLINE void nk_attention_backward_pair_bf16x32_genoa_(__m512i first_bf16x32, __m512i second_bf16x32,
                                                              nk_u32_t *pairs) {
    __m512i const lanes_i32x16 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    // Word 2i takes channel i of the first row and word 2i + 1 channel i of the second
    __m512i const low_i16x32 = _mm512_add_epi32(
        lanes_i32x16, _mm512_slli_epi32(_mm512_add_epi32(lanes_i32x16, _mm512_set1_epi32(32)), 16));
    __m512i const high_i16x32 = _mm512_add_epi16(low_i16x32, _mm512_set1_epi16(16));
    _mm512_storeu_si512(pairs, _mm512_permutex2var_epi16(first_bf16x32, low_i16x32, second_bf16x32));
    _mm512_storeu_si512(pairs + 16, _mm512_permutex2var_epi16(first_bf16x32, high_i16x32, second_bf16x32));
}

NUMKONG_INLINE void nk_attention_backward_zero_row_bf16_genoa_(nk_bf16_t *row, nk_size_t depth_padded) {
    for (nk_size_t channel = 0; channel < depth_padded; channel += 32)
        _mm512_storeu_si512(row + channel, _mm512_setzero_si512());
}

/** Clamps finite lanes past BF16's largest finite magnitude to it with their sign, so narrowing a
 *  finite F32 never yields an infinity; infinities and NaNs pass through. */
NUMKONG_INLINE __m512 nk_attention_backward_clamp_bf16_f32x16_genoa_(__m512 values_f32x16) {
    nk_bf16_t const largest_bf16 = NUMKONG_BF16_MAX;
    __m512 const largest_f32x16 = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_broadcastw_epi16(_mm_loadu_si16(&largest_bf16)), 16));
    // Range control 0x02 takes the smaller magnitude with the first operand's sign
    return _mm512_mask_range_ps(values_f32x16, (__mmask16)~_mm512_fpclass_ps_mask(values_f32x16, 0x99), values_f32x16,
                                largest_f32x16, 0x02);
}

/** Stages one block row: dO narrowed once to BF16 and Q as rows padded to @p depth_padded,
 *  returning D = dO · O in F32 from the rounded dO, so dP − D cancels between the same values. */
NUMKONG_INLINE nk_f32_t nk_attention_backward_row_bf16_genoa_(nk_f32_t const *output_gradient_row,
                                                              nk_f32_t const *output_row, nk_bf16_t const *query_row,
                                                              nk_size_t depth, nk_size_t depth_padded,
                                                              nk_bf16_t *gradient_staged, nk_bf16_t *query_staged) {
    __m512 dot_f32x16 = _mm512_setzero_ps();
    for (nk_size_t channel = 0; channel < depth_padded; channel += 32) {
        __mmask16 const low_m16 = channel < depth ? nk_attention_channel_mask_skylake_(channel, depth) : 0;
        __mmask16 const high_m16 = channel + 16 < depth ? nk_attention_channel_mask_skylake_(channel + 16, depth) : 0;
        nk_size_t const high_offset = high_m16 ? 16 : 0;
        __m512i const gradient_bf16x32 = nk_m512i_from_m512bh_(
            _mm512_cvtne2ps_pbh(nk_attention_backward_clamp_bf16_f32x16_genoa_(
                                    _mm512_maskz_loadu_ps(high_m16, output_gradient_row + channel + high_offset)),
                                nk_attention_backward_clamp_bf16_f32x16_genoa_(
                                    _mm512_maskz_loadu_ps(low_m16, output_gradient_row + channel))));
        __m512 const low_f32x16 = nk_bf16x16_to_f32x16_skylake_(_mm512_castsi512_si256(gradient_bf16x32));
        __m512 const high_f32x16 = nk_bf16x16_to_f32x16_skylake_(_mm512_extracti64x4_epi64(gradient_bf16x32, 1));
        dot_f32x16 = _mm512_fmadd_ps(low_f32x16, _mm512_maskz_loadu_ps(low_m16, output_row + channel), dot_f32x16);
        dot_f32x16 = _mm512_fmadd_ps(high_f32x16, _mm512_maskz_loadu_ps(high_m16, output_row + channel + high_offset),
                                     dot_f32x16);
        _mm512_storeu_si512(gradient_staged + channel, gradient_bf16x32);
        _mm512_storeu_si512(
            query_staged + channel,
            _mm512_maskz_loadu_epi16((__mmask32)low_m16 | ((__mmask32)high_m16 << 16), query_row + channel));
    }
    return nk_reduce_add_f32x16_skylake_(dot_f32x16);
}

/** Stages rows @p block_first up to @p block_first + @p live_rows of a task's flattened (head,
 *  row) grid into @p block, rows that see no key zero, and writes to @p range_begin and
 *  @p range_end the union of their visible keys clipped to @p key_begin up to @p key_end, empty
 *  when no row sees one. */
NUMKONG_INLINE void nk_attention_backward_rows_bf16_genoa_(
    nk_attention_backward_block_bf16_genoa_t const *block, nk_bf16_t const *queries, nk_f32_t const *output,
    nk_f32_t const *output_gradient, nk_f32_t const *log_sum_exp, nk_size_t head_count, nk_size_t depth,
    nk_size_t query_stride, nk_size_t output_stride, nk_size_t first_token, nk_size_t first_head, nk_size_t row_count,
    nk_i64_t first_position, nk_size_t position_count, nk_diagonal_band_t band, nk_size_t block_first,
    nk_size_t live_rows, nk_size_t key_begin, nk_size_t key_end, nk_size_t *range_begin, nk_size_t *range_end) {
    nk_size_t const rows = block->rows, depth_padded = block->depth_padded;
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    *range_begin = key_end, *range_end = key_begin;
    for (nk_size_t row = 0; row < rows; row++) {
        nk_bf16_t *query_row = block->query_rows + row * depth_padded;
        nk_bf16_t *gradient_row = block->gradient_rows + row * depth_padded;
        nk_size_t visible_first = 0, visible_last = 0;
        block->row_dots[row] = 0, block->log_sum_exp2[row] = 0, block->output_rows[row] = 0;
        block->visible_begin[row] = 0, block->visible_end[row] = 0;
        nk_size_t const flat = block_first + row, row_index = flat % row_count;
        nk_size_t const head_index = first_head + flat / row_count, token = first_token + row_index;
        nk_size_t const first_output = token * output_stride_floats + head_index * depth;
        if (row < live_rows)
            nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_index, position_count, &visible_first,
                                        &visible_last);
        if (visible_first < key_begin) visible_first = key_begin;
        if (visible_last > key_end) visible_last = key_end;
        // Rows that see no key of the range stay zero and never touch their dQ
        if (visible_first >= visible_last) {
            nk_attention_backward_zero_row_bf16_genoa_(query_row, depth_padded);
            nk_attention_backward_zero_row_bf16_genoa_(gradient_row, depth_padded);
            continue;
        }
        block->row_dots[row] = nk_attention_backward_row_bf16_genoa_(
            output_gradient + first_output, output + first_output,
            (nk_bf16_t const *)nk_advance_bytes_const_(queries, token * query_stride) + head_index * depth, depth,
            depth_padded, gradient_row, query_row);
        block->log_sum_exp2[row] = log_sum_exp[token * head_count + head_index] * NUMKONG_F32_LOG2E_;
        block->output_rows[row] = output + first_output;
        if (visible_first < *range_begin) *range_begin = visible_first;
        if (visible_last > *range_end) *range_end = visible_last;
        block->visible_begin[row] = (nk_i32_t)visible_first, block->visible_end[row] = (nk_i32_t)visible_last;
    }
    for (nk_size_t group = 0; group < rows; group += 16)
        for (nk_size_t channel = 0; channel < depth_padded; channel += 32) {
            __m512i query_b32x16[16], gradient_b32x16[16];
            for (nk_size_t row = 0; row < 16; row++)
                query_b32x16[row] = _mm512_loadu_si512(block->query_rows + (group + row) * depth_padded + channel),
                gradient_b32x16[row] = _mm512_loadu_si512(block->gradient_rows + (group + row) * depth_padded +
                                                          channel);
            nk_attention_transpose_b32x16x16_skylake_(query_b32x16);
            nk_attention_transpose_b32x16x16_skylake_(gradient_b32x16);
            for (nk_size_t lane = 0; lane < 16; lane++)
                _mm512_storeu_si512(block->queries_transposed + (channel / 2 + lane) * rows + group,
                                    query_b32x16[lane]),
                    _mm512_storeu_si512(block->gradients_transposed + (channel / 2 + lane) * rows + group,
                                        gradient_b32x16[lane]);
        }
    for (nk_size_t pair = 0; pair < rows / 2; pair++)
        for (nk_size_t channel = 0; channel < depth_padded; channel += 32) {
            nk_size_t const first = 2 * pair * depth_padded + channel;
            nk_attention_backward_pair_bf16x32_genoa_(_mm512_loadu_si512(block->query_rows + first),
                                                      _mm512_loadu_si512(block->query_rows + first + depth_padded),
                                                      block->query_pairs + pair * depth_padded + channel);
            nk_attention_backward_pair_bf16x32_genoa_(_mm512_loadu_si512(block->gradient_rows + first),
                                                      _mm512_loadu_si512(block->gradient_rows + first + depth_padded),
                                                      block->gradient_pairs + pair * depth_padded + channel);
        }
}

/** dS of 16 block rows from @p row_first against one key whose lanes in @p score_gradient_f32x16
 *  are not finite: where dO, V and O are finite, dO · (V − O) again as mantissa products under
 *  their largest exponent, then P and the scale through the serial
 *  @c nk_attention_backward_recentered_serial_, from the staged BF16 dO of the first sums. */
NUMKONG_INLINE __m512 nk_attention_backward_recenter_bf16x16_genoa_(
    __m512 score_gradient_f32x16, __m512 weight_f32x16, nk_attention_backward_block_bf16_genoa_t const *block,
    nk_size_t row_first, nk_bf16_t const *value_row, nk_size_t depth, nk_f32_t scale) {
    // Quiet NaN, both infinities and signaling NaN
    if (!_mm512_fpclass_ps_mask(score_gradient_f32x16, 0x99)) return score_gradient_f32x16;
    __m512 const half_f32x16 = _mm512_set1_ps(0.5f);
    nk_f32_t gradients[16], weights[16];
    _mm512_storeu_ps(gradients, score_gradient_f32x16), _mm512_storeu_ps(weights, weight_f32x16);
    for (nk_size_t lane = 0; lane < 16; lane++) {
        nk_f32_t const *output_row = block->output_rows[row_first + lane];
        if (!output_row || nk_f32_is_finite_serial_(gradients[lane])) continue;
        nk_bf16_t const *gradient_row = block->gradient_rows + (row_first + lane) * block->depth_padded;
        __mmask16 special_m16 = 0;
        __m512 largest_f32x16 = _mm512_set1_ps(-NUMKONG_F32_INF);
        for (nk_size_t channel = 0; channel < depth; channel += 16) {
            __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel, depth);
            __m512 const gradient_f32x16 = nk_bf16x16_to_f32x16_skylake_(
                _mm256_maskz_loadu_epi16(channel_m16, gradient_row + channel));
            __m512 const difference_f32x16 = _mm512_sub_ps(
                _mm512_mul_ps(nk_bf16x16_to_f32x16_skylake_(_mm256_maskz_loadu_epi16(channel_m16, value_row + channel)),
                              half_f32x16),
                _mm512_mul_ps(_mm512_maskz_loadu_ps(channel_m16, output_row + channel), half_f32x16));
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
            __m512 const gradient_f32x16 = nk_bf16x16_to_f32x16_skylake_(
                _mm256_maskz_loadu_epi16(channel_m16, gradient_row + channel));
            __m512 const difference_f32x16 = _mm512_sub_ps(
                _mm512_mul_ps(nk_bf16x16_to_f32x16_skylake_(_mm256_maskz_loadu_epi16(channel_m16, value_row + channel)),
                              half_f32x16),
                _mm512_mul_ps(_mm512_maskz_loadu_ps(channel_m16, output_row + channel), half_f32x16));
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

/** Weights P and score gradients dS of keys @p position and @p position + 1 for 16 block rows from
 *  @p row_first, from their scores Sᵀ and products dPᵀ: each rounded once to BF16 into the two
 *  keys' rows of @p weights and @p score_gradients, @p strip_stride apart, and dS as key pairs per
 *  row into @p score_gradient_pairs. Keys outside a row's band weigh zero. The two keys' BF16 V
 *  rows serve @c nk_attention_backward_recenter_bf16x16_genoa_. */
NUMKONG_INLINE void nk_attention_backward_weights_f32x16x2_genoa_(
    __m512 first_scores_f32x16, __m512 first_products_f32x16, __m512 second_scores_f32x16,
    __m512 second_products_f32x16, nk_bf16_t const *first_value_row, nk_bf16_t const *second_value_row, nk_size_t depth,
    nk_size_t position, nk_attention_backward_block_bf16_genoa_t const *block, nk_size_t row_first, nk_f32_t scale,
    nk_f32_t scale2, nk_bf16_t *weights, nk_bf16_t *score_gradients, nk_size_t strip_stride,
    nk_u32_t *score_gradient_pairs) {
    __m512i const visible_begin_i32x16 = _mm512_loadu_si512(block->visible_begin + row_first);
    __m512i const visible_end_i32x16 = _mm512_loadu_si512(block->visible_end + row_first);
    __m512 const log_sum_exp2_f32x16 = _mm512_loadu_ps(block->log_sum_exp2 + row_first);
    __m512 const row_dots_f32x16 = _mm512_loadu_ps(block->row_dots + row_first);
    __m512 const scale_f32x16 = _mm512_set1_ps(scale), scale2_f32x16 = _mm512_set1_ps(scale2);
    __m512 scores_f32x16[2] = {first_scores_f32x16, second_scores_f32x16};
    __m512 products_f32x16[2] = {first_products_f32x16, second_products_f32x16};
    nk_bf16_t const *value_rows[2] = {first_value_row, second_value_row};
    __m512 score_gradients_f32x16[2];
    for (nk_size_t key = 0; key < 2; key++) {
        __m512i const position_i32x16 = _mm512_set1_epi32((int)(position + key));
        __mmask16 const visible_m16 = _mm512_cmple_epi32_mask(visible_begin_i32x16, position_i32x16) &
                                      _mm512_cmplt_epi32_mask(position_i32x16, visible_end_i32x16);
        __m512 const weight_f32x16 = _mm512_maskz_mov_ps(
            visible_m16,
            nk_exp2_f32x16_skylake_(_mm512_fmsub_ps(scores_f32x16[key], scale2_f32x16, log_sum_exp2_f32x16)));
        score_gradients_f32x16[key] = nk_attention_backward_clamp_bf16_f32x16_genoa_(
            nk_attention_backward_recenter_bf16x16_genoa_(
                _mm512_maskz_mul_ps(visible_m16,
                                    _mm512_mul_ps(weight_f32x16, _mm512_sub_ps(products_f32x16[key], row_dots_f32x16)),
                                    scale_f32x16),
                weight_f32x16, block, row_first, value_rows[key], depth, scale));
        _mm256_storeu_si256(
            (__m256i *)(weights + key * strip_stride + row_first),
            nk_m256i_from_m256bh_(_mm512_cvtneps_pbh(nk_attention_backward_clamp_bf16_f32x16_genoa_(weight_f32x16))));
        _mm256_storeu_si256((__m256i *)(score_gradients + key * strip_stride + row_first),
                            nk_m256i_from_m256bh_(_mm512_cvtneps_pbh(score_gradients_f32x16[key])));
    }
    __m512i const lanes_i32x16 = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512i const interleave_i16x32 = _mm512_add_epi32(
        lanes_i32x16, _mm512_slli_epi32(_mm512_add_epi32(lanes_i32x16, _mm512_set1_epi32(16)), 16));
    _mm512_storeu_si512(
        score_gradient_pairs + row_first,
        _mm512_permutexvar_epi16(interleave_i16x32, nk_m512i_from_m512bh_(_mm512_cvtne2ps_pbh(
                                                        score_gradients_f32x16[1], score_gradients_f32x16[0]))));
}

/** Adds @p factor times @p depth channels of one BF16 row into an F32 row. */
NUMKONG_INLINE void nk_attention_backward_add_row_bf16_genoa_(nk_bf16_t const *source, __m512 factor_f32x16,
                                                              nk_size_t depth, nk_f32_t *target) {
    for (nk_size_t channel = 0; channel < depth; channel += 16) {
        __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel, depth);
        __m512 const source_f32x16 = nk_bf16x16_to_f32x16_skylake_(
            _mm256_maskz_loadu_epi16(channel_m16, source + channel));
        _mm512_mask_storeu_ps(
            target + channel, channel_m16,
            _mm512_fmadd_ps(factor_f32x16, source_f32x16, _mm512_maskz_loadu_ps(channel_m16, target + channel)));
    }
}

/** Adds P times a BF16 dO row and dS times a BF16 Q row into F32 dV and dK rows. */
NUMKONG_INLINE void nk_attention_backward_add_rows_bf16_genoa_(nk_bf16_t const *gradient_row,
                                                               nk_bf16_t const *query_row, __m512 weight_f32x16,
                                                               __m512 score_gradient_f32x16, nk_size_t depth,
                                                               nk_f32_t *value_gradient_row,
                                                               nk_f32_t *key_gradient_row) {
    nk_attention_backward_add_row_bf16_genoa_(gradient_row, weight_f32x16, depth, value_gradient_row);
    nk_attention_backward_add_row_bf16_genoa_(query_row, score_gradient_f32x16, depth, key_gradient_row);
}

/** Whether all @p count BF16 values are finite; NaN and infinity alike fail. */
NUMKONG_INLINE int nk_attention_backward_finite_bf16_genoa_(nk_bf16_t const *values, nk_size_t count) {
    __m512i const exponent_i16x32 = _mm512_set1_epi16(0x7F80);
    __mmask32 special_m32 = 0;
    for (nk_size_t index = 0; index < count; index += 32) {
        nk_size_t const live = count - index < 32 ? count - index : 32;
        __mmask32 const live_m32 = (__mmask32)(0xFFFFFFFFull >> (32 - live));
        __m512i const bits_i16x32 = _mm512_and_si512(_mm512_maskz_loadu_epi16(live_m32, values + index),
                                                     exponent_i16x32);
        special_m32 |= _mm512_mask_cmpeq_epi16_mask(live_m32, bits_i16x32, exponent_i16x32);
    }
    return special_m32 == 0;
}

/** One BF16 strip or pair value as F32 in every lane. */
NUMKONG_INLINE __m512 nk_attention_backward_broadcast_bf16_genoa_(nk_u16_t bits) {
    return _mm512_castsi512_ps(_mm512_set1_epi32((int)((nk_u32_t)bits << 16)));
}

/** The masked dV and dK of a key tile: each live row adds P · dO and dS · Q only to the keys it
 *  sees, from the block's BF16 rows and strips, into F32 rows @p gradient_stride_floats apart. */
NUMKONG_INLINE void nk_attention_backward_keys_masked_bf16_genoa_(
    nk_bf16_t const *weights, nk_bf16_t const *score_gradients, nk_size_t strip_stride,
    nk_attention_backward_block_bf16_genoa_t const *block, nk_size_t live_rows, nk_size_t tile_first,
    nk_size_t tile_live, nk_size_t depth, nk_f32_t *value_gradient_rows, nk_f32_t *key_gradient_rows,
    nk_size_t gradient_stride_floats) {
    nk_size_t const depth_padded = block->depth_padded;
    nk_u16_t const *weight_bits = (nk_u16_t const *)weights, *score_gradient_bits = (nk_u16_t const *)score_gradients;
    for (nk_size_t row = 0; row < live_rows; row++)
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_i32_t const position = (nk_i32_t)(tile_first + key);
            if (position < block->visible_begin[row] || position >= block->visible_end[row]) continue;
            __m512 const weight_f32x16 = nk_attention_backward_broadcast_bf16_genoa_(
                weight_bits[key * strip_stride + row]);
            __m512 const score_gradient_f32x16 = nk_attention_backward_broadcast_bf16_genoa_(
                score_gradient_bits[key * strip_stride + row]);
            nk_attention_backward_add_rows_bf16_genoa_(
                block->gradient_rows + row * depth_padded, block->query_rows + row * depth_padded, weight_f32x16,
                score_gradient_f32x16, depth, value_gradient_rows + key * gradient_stride_floats,
                key_gradient_rows + key * gradient_stride_floats);
        }
}

/** The masked dQ of four block rows from @p first_row: each adds dS · K only over the keys of
 *  @p range_begin up to @p range_end it sees, from BF16 key rows @p depth_padded apart from key
 *  @p key_first, and from the panel's dS key pairs from key @p key_begin. */
NUMKONG_INLINE void nk_attention_backward_queries_masked_bf16_genoa_(
    nk_bf16_t const *keys, nk_size_t key_first, nk_u32_t const *score_gradient_pairs, nk_size_t key_begin,
    nk_size_t range_begin, nk_size_t range_end, nk_attention_backward_block_bf16_genoa_t const *block, nk_size_t depth,
    nk_size_t first_row, nk_f32_t *const query_gradient_rows[4]) {
    nk_size_t const rows = block->rows, depth_padded = block->depth_padded;
    for (nk_size_t position = range_begin; position < range_end; position++)
        for (nk_size_t offset = 0; offset < 4; offset++) {
            nk_size_t const row = first_row + offset;
            if (!query_gradient_rows[offset] || (nk_i32_t)position < block->visible_begin[row] ||
                (nk_i32_t)position >= block->visible_end[row])
                continue;
            nk_u16_t const *pair_bits = (nk_u16_t const *)(score_gradient_pairs + (position - key_begin) / 2 * rows +
                                                           row);
            nk_attention_backward_add_row_bf16_genoa_(
                keys + (position - key_first) * depth_padded,
                nk_attention_backward_broadcast_bf16_genoa_(pair_bits[(position - key_begin) % 2]), depth,
                query_gradient_rows[offset]);
        }
}

/** Adds the P and dS strips of @p tile_live keys over the block's row pairs, times row pairs of dO
 *  and Q, into F32 dV and dK rows: four keys × 32 channels of @c vdpbf16ps accumulators. */
NUMKONG_INLINE void nk_attention_backward_keys_bf16x32x2_genoa_(
    nk_bf16_t const *weights, nk_bf16_t const *score_gradients, nk_size_t strip_stride,
    nk_attention_backward_block_bf16_genoa_t const *block, nk_size_t live_rows, nk_size_t tile_live, nk_size_t depth,
    nk_f32_t *value_gradient_rows, nk_f32_t *key_gradient_rows, nk_size_t gradient_stride_floats) {
    nk_size_t const depth_padded = block->depth_padded, pairs = nk_size_divide_round_up_(live_rows, 2);
    for (nk_size_t channel = 0; channel < depth_padded; channel += 32) {
        __mmask16 const low_m16 = channel < depth ? nk_attention_channel_mask_skylake_(channel, depth) : 0;
        __mmask16 const high_m16 = channel + 16 < depth ? nk_attention_channel_mask_skylake_(channel + 16, depth) : 0;
        nk_size_t const high_offset = high_m16 ? 16 : 0;
        __m512 value_gradients_f32x16[4][2], key_gradients_f32x16[4][2];
        for (nk_size_t key = 0; key < 4; key++) {
            // A dead key reads nothing through a zero mask at the last live key's rows
            nk_size_t const live_key = key < tile_live ? key : tile_live - 1;
            nk_f32_t const *value_row = value_gradient_rows + live_key * gradient_stride_floats + channel;
            nk_f32_t const *key_row = key_gradient_rows + live_key * gradient_stride_floats + channel;
            __mmask16 const live_low_m16 = key < tile_live ? low_m16 : 0;
            __mmask16 const live_high_m16 = key < tile_live ? high_m16 : 0;
            value_gradients_f32x16[key][0] = _mm512_maskz_loadu_ps(live_low_m16, value_row);
            value_gradients_f32x16[key][1] = _mm512_maskz_loadu_ps(live_high_m16, value_row + high_offset);
            key_gradients_f32x16[key][0] = _mm512_maskz_loadu_ps(live_low_m16, key_row);
            key_gradients_f32x16[key][1] = _mm512_maskz_loadu_ps(live_high_m16, key_row + high_offset);
        }
        for (nk_size_t pair = 0; pair < pairs; pair++) {
            nk_u32_t const *gradient_pair = block->gradient_pairs + pair * depth_padded + channel;
            nk_u32_t const *query_pair = block->query_pairs + pair * depth_padded + channel;
            __m512bh const gradient0_bf16x32 = nk_m512bh_from_m512i_(_mm512_loadu_si512(gradient_pair));
            __m512bh const gradient1_bf16x32 = nk_m512bh_from_m512i_(_mm512_loadu_si512(gradient_pair + 16));
            __m512bh const query0_bf16x32 = nk_m512bh_from_m512i_(_mm512_loadu_si512(query_pair));
            __m512bh const query1_bf16x32 = nk_m512bh_from_m512i_(_mm512_loadu_si512(query_pair + 16));
            for (nk_size_t key = 0; key < 4; key++) {
                nk_u32_t const *weight_pairs = (nk_u32_t const *)(weights + key * strip_stride);
                nk_u32_t const *score_gradient_row_pairs = (nk_u32_t const *)(score_gradients + key * strip_stride);
                __m512bh const weight_bf16x32 = nk_m512bh_from_m512i_(_mm512_set1_epi32((int)weight_pairs[pair]));
                __m512bh const score_gradient_bf16x32 = nk_m512bh_from_m512i_(
                    _mm512_set1_epi32((int)score_gradient_row_pairs[pair]));
                value_gradients_f32x16[key][0] = _mm512_dpbf16_ps(value_gradients_f32x16[key][0], weight_bf16x32,
                                                                  gradient0_bf16x32);
                value_gradients_f32x16[key][1] = _mm512_dpbf16_ps(value_gradients_f32x16[key][1], weight_bf16x32,
                                                                  gradient1_bf16x32);
                key_gradients_f32x16[key][0] = _mm512_dpbf16_ps(key_gradients_f32x16[key][0], score_gradient_bf16x32,
                                                                query0_bf16x32);
                key_gradients_f32x16[key][1] = _mm512_dpbf16_ps(key_gradients_f32x16[key][1], score_gradient_bf16x32,
                                                                query1_bf16x32);
            }
        }
        for (nk_size_t key = 0; key < tile_live; key++) {
            nk_f32_t *value_row = value_gradient_rows + key * gradient_stride_floats + channel;
            nk_f32_t *key_row = key_gradient_rows + key * gradient_stride_floats + channel;
            _mm512_mask_storeu_ps(value_row, low_m16, value_gradients_f32x16[key][0]);
            _mm512_mask_storeu_ps(value_row + high_offset, high_m16, value_gradients_f32x16[key][1]);
            _mm512_mask_storeu_ps(key_row, low_m16, key_gradients_f32x16[key][0]);
            _mm512_mask_storeu_ps(key_row + high_offset, high_m16, key_gradients_f32x16[key][1]);
        }
    }
}

#if NUMKONG_TARGET_GENOA
#if NUMKONG_FAMILY_ATTENTION
NUMKONG_INLINE void nk_attention_pack_bf16_genoa_(                                     //
    nk_bf16_t const *keys, nk_bf16_t const *values,                                    //
    nk_size_t key_value_head_count, nk_size_t depth,                                   //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed,              //
    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, depth_padded * sizeof(nk_bf16_t), nk_cap_genoa_k);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                depth_padded * sizeof(nk_bf16_t));
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_values = slot_positions * depth_padded;
        nk_bf16_t *keys_plane = (nk_bf16_t *)(payload_base + payload_offset) + key_value_head_idx * plane_values;
        nk_bf16_t *values_plane = keys_plane + key_value_head_count * plane_values;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions,
                                            depth_padded * sizeof(nk_bf16_t));
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions,
                                            depth_padded * sizeof(nk_bf16_t));
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_attention_narrow_bf16_genoa_((char const *)keys + (position_first + position_idx) * key_stride +
                                                key_value_head_idx * depth * sizeof(nk_bf16_t),
                                            keys_plane + position_idx * depth_padded, depth, depth_padded);
            nk_attention_narrow_bf16_genoa_((char const *)values + (position_first + position_idx) * value_stride +
                                                key_value_head_idx * depth * sizeof(nk_bf16_t),
                                            values_plane + position_idx * depth_padded, depth, depth_padded);
        }
    }
}

NUMKONG_INLINE void nk_attention_pack_e4m3_genoa_(                                     //
    nk_e4m3_t const *keys, nk_e4m3_t const *values,                                    //
    nk_size_t key_value_head_count, nk_size_t depth,                                   //
    nk_u32_t const *key_offsets, nk_u32_t const *key_lengths, nk_size_t segment_count, //
    nk_size_t key_stride, nk_size_t value_stride, void *key_value_packed,              //
    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32);
    nk_attention_pack_directory_(key_value_packed, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                 tasks_begin, 1, depth_padded * sizeof(nk_bf16_t), nk_cap_genoa_k);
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
                nk_attention_pack_slot_serial_(key_offsets, payload_segment), key_value_head_count, 1,
                depth_padded * sizeof(nk_bf16_t));
        nk_size_t const position_count = nk_attention_pack_key_count_serial_(key_offsets, key_lengths, segment_idx);
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_idx);
        nk_size_t const position_first = key_offsets[segment_idx];
        nk_size_t const plane_values = slot_positions * depth_padded;
        nk_bf16_t *keys_plane = (nk_bf16_t *)(payload_base + payload_offset) + key_value_head_idx * plane_values;
        nk_bf16_t *values_plane = keys_plane + key_value_head_count * plane_values;
        nk_attention_pack_zero_rows_serial_(keys_plane, position_count, slot_positions,
                                            depth_padded * sizeof(nk_bf16_t));
        nk_attention_pack_zero_rows_serial_(values_plane, position_count, slot_positions,
                                            depth_padded * sizeof(nk_bf16_t));
        for (nk_size_t position_idx = 0; position_idx < position_count; position_idx++) {
            nk_attention_narrow_e4m3_genoa_((char const *)keys + (position_first + position_idx) * key_stride +
                                                key_value_head_idx * depth * sizeof(nk_e4m3_t),
                                            keys_plane + position_idx * depth_padded, depth, depth_padded);
            nk_attention_narrow_e4m3_genoa_((char const *)values + (position_first + position_idx) * value_stride +
                                                key_value_head_idx * depth * sizeof(nk_e4m3_t),
                                            values_plane + position_idx * depth_padded, depth, depth_padded);
        }
    }
}

/** Appends rows after each segment's keys in a Genoa BF16 pack, using its own row writer. */
NUMKONG_INLINE void nk_attention_append_bf16_genoa_(nk_bf16_t const *keys, nk_bf16_t const *values,
                                                    nk_u32_t const *append_counts, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32),
                    row_bytes = depth_padded * sizeof(nk_bf16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_narrow_bf16_genoa_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                (nk_bf16_t *)(task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_narrow_bf16_genoa_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_bf16_t),
                (nk_bf16_t *)(task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Appends rows after each segment's keys in a Genoa E4M3 pack, using its own row writer. */
NUMKONG_INLINE void nk_attention_append_e4m3_genoa_(nk_e4m3_t const *keys, nk_e4m3_t const *values,
                                                    nk_u32_t const *append_counts, nk_size_t key_stride,
                                                    nk_size_t value_stride, void *key_value_packed,
                                                    nk_size_t tasks_begin, nk_size_t tasks_end) {
    nk_attention_packed_header_t const *header = (nk_attention_packed_header_t const *)key_value_packed;
    nk_size_t const depth = header->depth, total_tasks = header->segments * header->key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32),
                    row_bytes = depth_padded * sizeof(nk_bf16_t);
    if (tasks_end > total_tasks) tasks_end = total_tasks;
    nk_size_t row_segment = 0, first_row = 0;
    for (nk_size_t task_idx = tasks_begin; task_idx < tasks_end; task_idx++) {
        nk_attention_append_task_t const task = nk_attention_append_task_serial_(
            key_value_packed, append_counts, task_idx, 1, row_bytes, &row_segment, &first_row);
        for (nk_size_t row_idx = 0; row_idx < task.rows; row_idx++) {
            nk_size_t const source = task.first_row + row_idx, position = task.length + row_idx;
            nk_attention_narrow_e4m3_genoa_(
                (nk_byte_t const *)keys + source * key_stride + task.key_value_head * depth * sizeof(nk_e4m3_t),
                (nk_bf16_t *)(task.keys_plane + position * row_bytes), depth, depth_padded);
            nk_attention_narrow_e4m3_genoa_(
                (nk_byte_t const *)values + source * value_stride + task.key_value_head * depth * sizeof(nk_e4m3_t),
                (nk_bf16_t *)(task.values_plane + position * row_bytes), depth, depth_padded);
        }
        nk_attention_append_advance_serial_(key_value_packed, append_counts, &task);
    }
}

/** Adds one depth chunk of the panel's scores: @c vdpbf16ps against the narrowed query, four KV
 *  rows in flight. */
NUMKONG_INLINE void nk_attention_scores_chunk_genoa_(nk_bf16_t const *query_row, nk_f32_t *scores,
                                                     nk_bf16_t const *keys_rows, nk_size_t panel_length,
                                                     nk_size_t chunk_padded, nk_size_t depth_padded) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx += 4) {
        // Rows past the panel repeat the last live one; scores go unread.
        nk_size_t const live_last = panel_length - position_idx - 1;
        nk_bf16_t const *keys_row0 = keys_rows + position_idx * depth_padded;
        nk_bf16_t const *keys_row1 = keys_row0 + (live_last < 1 ? live_last : 1) * depth_padded;
        nk_bf16_t const *keys_row2 = keys_row0 + (live_last < 2 ? live_last : 2) * depth_padded;
        nk_bf16_t const *keys_row3 = keys_row0 + (live_last < 3 ? live_last : 3) * depth_padded;
        __m512 accumulator0_f32x16 = _mm512_setzero_ps(), accumulator1_f32x16 = _mm512_setzero_ps();
        __m512 accumulator2_f32x16 = _mm512_setzero_ps(), accumulator3_f32x16 = _mm512_setzero_ps();
        for (nk_size_t channel_idx = 0; channel_idx < chunk_padded; channel_idx += 32) {
            __m512bh const query_bf16x32 = nk_m512bh_from_m512i_(_mm512_load_si512(query_row + channel_idx));
            accumulator0_f32x16 = _mm512_dpbf16_ps(accumulator0_f32x16, query_bf16x32,
                                                   nk_m512bh_from_m512i_(_mm512_loadu_si512(keys_row0 + channel_idx)));
            accumulator1_f32x16 = _mm512_dpbf16_ps(accumulator1_f32x16, query_bf16x32,
                                                   nk_m512bh_from_m512i_(_mm512_loadu_si512(keys_row1 + channel_idx)));
            accumulator2_f32x16 = _mm512_dpbf16_ps(accumulator2_f32x16, query_bf16x32,
                                                   nk_m512bh_from_m512i_(_mm512_loadu_si512(keys_row2 + channel_idx)));
            accumulator3_f32x16 = _mm512_dpbf16_ps(accumulator3_f32x16, query_bf16x32,
                                                   nk_m512bh_from_m512i_(_mm512_loadu_si512(keys_row3 + channel_idx)));
        }
        scores[position_idx + 0] += nk_reduce_add_f32x16_skylake_(accumulator0_f32x16);
        scores[position_idx + 1] += nk_reduce_add_f32x16_skylake_(accumulator1_f32x16);
        scores[position_idx + 2] += nk_reduce_add_f32x16_skylake_(accumulator2_f32x16);
        scores[position_idx + 3] += nk_reduce_add_f32x16_skylake_(accumulator3_f32x16);
    }
}

/** Rounds the panel's @p count weights once to BF16, as the weighted values read BF16
 *  and MX attention. */
NUMKONG_INLINE void nk_attention_round_weights_bf16_genoa_(nk_f32_t *scores, nk_size_t count) {
    for (nk_size_t weight_index = 0; weight_index < count; weight_index += 16) {
        __mmask16 const weight_m16 = nk_attention_channel_mask_skylake_(weight_index, count);
        __m512 const weights_f32x16 = _mm512_maskz_loadu_ps(weight_m16, scores + weight_index);
        __m256bh const weights_bf16x16 = _mm512_cvtneps_pbh(weights_f32x16);
        _mm512_mask_storeu_ps(scores + weight_index, weight_m16, _mm512_cvtpbh_ps(weights_bf16x16));
    }
}

/** Rounds the panel's @p count weights once to F16, as the weighted values read F16
 *  and E4M3 attention. */
NUMKONG_INLINE void nk_attention_round_weights_f16_genoa_(nk_f32_t *scores, nk_size_t count) {
    for (nk_size_t weight_index = 0; weight_index < count; weight_index += 16) {
        __mmask16 const weight_m16 = nk_attention_channel_mask_skylake_(weight_index, count);
        __m512 const weights_f32x16 = _mm512_maskz_loadu_ps(weight_m16, scores + weight_index);
        __m256i const weights_f16x16 = _mm512_cvtps_ph(weights_f32x16, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm512_mask_storeu_ps(scores + weight_index, weight_m16, _mm512_cvtph_ps(weights_f16x16));
    }
}

/** Adds the panel's weights times its BF16 V rows into @p output_row. */
NUMKONG_INLINE void nk_attention_weighted_sum_genoa_(nk_f32_t *output_row, nk_f32_t const *scores,
                                                     nk_bf16_t const *values_rows, nk_size_t panel_length,
                                                     nk_size_t depth, nk_size_t depth_padded) {
    for (nk_size_t position_idx = 0; position_idx < panel_length; position_idx++) {
        __m512 const weight_f32x16 = _mm512_set1_ps(scores[position_idx]);
        nk_bf16_t const *values_row = values_rows + position_idx * depth_padded;
        for (nk_size_t channel_idx = 0; channel_idx < depth; channel_idx += 16) {
            __mmask16 const channel_m16 = nk_attention_channel_mask_skylake_(channel_idx, depth);
            __m512 const v_f32x16 = nk_bf16x16_to_f32x16_skylake_(
                _mm256_loadu_si256((__m256i const *)(values_row + channel_idx)));
            _mm512_mask_storeu_ps(
                output_row + channel_idx, channel_m16,
                _mm512_fmadd_ps(weight_f32x16, v_f32x16, _mm512_maskz_loadu_ps(channel_m16, output_row + channel_idx)));
        }
    }
}

/** Adds the panels of one BF16 query row, keys from @p key_begin up to @p key_end, into
 *  @p output_row: narrowing @p query_source into @p query_row a depth chunk at a time, scoring
 *  each panel into @p scores and rounding its weights once to BF16, with the online maximum and
 *  sum in @p running_max2 and @p running_sum. */
NUMKONG_INLINE void nk_attention_sweep_panels_bf16_genoa_(nk_byte_t const *query_source, nk_bf16_t *query_row,
                                                          nk_f32_t *scores, nk_bf16_t const *keys_plane,
                                                          nk_bf16_t const *values_plane, nk_size_t key_begin,
                                                          nk_size_t key_end, nk_size_t depth, nk_size_t depth_padded,
                                                          nk_f32_t scale2, nk_f32_t *running_max2,
                                                          nk_f32_t *running_sum, nk_f32_t *output_row) {
    nk_size_t const panel_width = nk_attention_panel_genoa_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_size_t position_idx = 0;
        for (; position_idx < panel_length; position_idx += 16)
            _mm512_store_ps(scores + position_idx, _mm512_setzero_ps());
        for (nk_size_t chunk_start = 0; chunk_start < depth_padded; chunk_start += nk_attention_depth_chunk_genoa_k) {
            nk_size_t const chunk_padded = depth_padded - chunk_start < nk_attention_depth_chunk_genoa_k
                                               ? depth_padded - chunk_start
                                               : nk_attention_depth_chunk_genoa_k;
            nk_attention_narrow_bf16_genoa_(query_source + chunk_start * sizeof(nk_bf16_t), query_row,
                                            depth - chunk_start < chunk_padded ? depth - chunk_start : chunk_padded,
                                            chunk_padded);
            nk_attention_scores_chunk_genoa_(query_row, scores, keys_plane + panel_start * depth_padded + chunk_start,
                                             panel_length, chunk_padded, depth_padded);
        }

        nk_f32_t const correction = nk_attention_softmax_panel_skylake_(scores, panel_length, scale2, running_max2,
                                                                        running_sum);
        nk_attention_scale_row_skylake_(output_row, depth, correction);
        nk_attention_round_weights_bf16_genoa_(scores, panel_length);
        nk_attention_weighted_sum_genoa_(output_row, scores, values_plane + panel_start * depth_padded, panel_length,
                                         depth, depth_padded);
    }
}

/** BF16 attention core over BF16 planes: per query row, panel-flash with an exact online
 *  correction; scores use @c vdpbf16ps with four KV rows in flight. */
NUMKONG_INLINE void nk_attention_packed_bf16_genoa_(                                                 //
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
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_bf16_t query_row[nk_attention_depth_chunk_genoa_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_genoa_k];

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
            nk_size_t const plane_values = slot_positions * depth_padded;
            nk_bf16_t const *keys_plane = (nk_bf16_t const *)(payload_base + payload_offsets[segment_idx]) +
                                          (head_idx / head_group_size) * plane_values;
            nk_bf16_t const *values_plane = keys_plane + key_value_head_count * plane_values;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_byte_t const *query_source = (nk_byte_t const *)queries + (query_first + row_idx) * query_stride +
                                                head_idx * depth * sizeof(nk_bf16_t);
                nk_size_t const token = query_first + row_idx;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_attention_zero_row_skylake_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_sweep_panels_bf16_genoa_(query_source, query_row, scores, keys_plane, values_plane,
                                                      key_begin, key_end, depth, depth_padded, scale2, &running_max2,
                                                      &running_sum, output_row);

                nk_attention_scale_row_skylake_(output_row, depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
}

/** BF16 workspace of the Genoa backward: a panel of key pairs, the scratch of one 32-row block, its
 *  P and dS strips of one key tile, and the dS key pairs of the panel. */
NUMKONG_INLINE nk_size_t nk_attention_backward_bytes_bf16_genoa_(nk_size_t depth) {
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32), rows = nk_attention_backward_rows_genoa_k;
    nk_size_t const panel = nk_attention_panel_genoa_k + nk_attention_backward_keys_genoa_k;
    return panel * depth_padded * sizeof(nk_bf16_t) +
           nk_attention_backward_block_bytes_bf16_genoa_(rows, depth_padded) +
           2 * nk_attention_backward_keys_genoa_k * rows * sizeof(nk_bf16_t) + panel / 2 * rows * sizeof(nk_u32_t);
}

/** Sᵀ and dPᵀ of four keys against the block's 32 rows with @c vdpbf16ps, broadcasting channel
 *  pairs of the key and value rows straight from the pack, then their P and dS strips and key
 *  pairs. Keys past @p tile_live repeat the last live row and stay invisible. */
NUMKONG_INLINE void nk_attention_backward_scores_bf16x32x2_genoa_(
    nk_bf16_t const *keys_plane, nk_bf16_t const *values_plane, nk_size_t tile_first, nk_size_t tile_live,
    nk_size_t depth, nk_attention_backward_block_bf16_genoa_t const *block, nk_f32_t scale, nk_f32_t scale2,
    nk_bf16_t *weights, nk_bf16_t *score_gradients, nk_u32_t *score_gradient_pairs) {
    nk_size_t const rows = block->rows, depth_padded = block->depth_padded,
                    channel_pairs = nk_size_divide_round_up_(depth, 2);
    nk_u32_t const *key_rows[4], *value_rows[4];
    for (nk_size_t key = 0; key < 4; key++) {
        nk_size_t const offset = (tile_first + (key < tile_live ? key : tile_live - 1)) * depth_padded;
        key_rows[key] = (nk_u32_t const *)(keys_plane + offset),
        value_rows[key] = (nk_u32_t const *)(values_plane + offset);
    }
    __m512 scores_f32x16[4][2], products_f32x16[4][2];
    for (nk_size_t key = 0; key < 4; key++)
        for (nk_size_t half = 0; half < 2; half++)
            scores_f32x16[key][half] = _mm512_setzero_ps(), products_f32x16[key][half] = _mm512_setzero_ps();
    for (nk_size_t pair = 0; pair < channel_pairs; pair++) {
        __m512bh const query0_bf16x32 = nk_m512bh_from_m512i_(
            _mm512_loadu_si512(block->queries_transposed + pair * rows));
        __m512bh const query1_bf16x32 = nk_m512bh_from_m512i_(
            _mm512_loadu_si512(block->queries_transposed + pair * rows + 16));
        __m512bh const gradient0_bf16x32 = nk_m512bh_from_m512i_(
            _mm512_loadu_si512(block->gradients_transposed + pair * rows));
        __m512bh const gradient1_bf16x32 = nk_m512bh_from_m512i_(
            _mm512_loadu_si512(block->gradients_transposed + pair * rows + 16));
        for (nk_size_t key = 0; key < 4; key++) {
            __m512bh const key_bf16x32 = nk_m512bh_from_m512i_(_mm512_set1_epi32((int)key_rows[key][pair]));
            __m512bh const value_bf16x32 = nk_m512bh_from_m512i_(_mm512_set1_epi32((int)value_rows[key][pair]));
            scores_f32x16[key][0] = _mm512_dpbf16_ps(scores_f32x16[key][0], key_bf16x32, query0_bf16x32);
            scores_f32x16[key][1] = _mm512_dpbf16_ps(scores_f32x16[key][1], key_bf16x32, query1_bf16x32);
            products_f32x16[key][0] = _mm512_dpbf16_ps(products_f32x16[key][0], value_bf16x32, gradient0_bf16x32);
            products_f32x16[key][1] = _mm512_dpbf16_ps(products_f32x16[key][1], value_bf16x32, gradient1_bf16x32);
        }
    }
    for (nk_size_t key = 0; key < 4; key += 2)
        for (nk_size_t half = 0; half < 2; half++)
            nk_attention_backward_weights_f32x16x2_genoa_(
                scores_f32x16[key][half], products_f32x16[key][half], scores_f32x16[key + 1][half],
                products_f32x16[key + 1][half], (nk_bf16_t const *)value_rows[key],
                (nk_bf16_t const *)value_rows[key + 1], depth, tile_first + key, block, half * 16, scale, scale2,
                weights + key * rows, score_gradients + key * rows, rows, score_gradient_pairs + key / 2 * rows);
}

/** dQ of four block rows over the key pairs @p pair_begin up to @p pair_end of the panel: their dS
 *  pairs, one broadcast per row and pair, times key pairs, 64 channels at a time. */
NUMKONG_INLINE void nk_attention_backward_queries_bf16x32x4_genoa_(nk_u32_t const *key_pairs,
                                                                   nk_u32_t const *score_gradient_pairs,
                                                                   nk_size_t pair_begin, nk_size_t pair_end,
                                                                   nk_size_t rows, nk_size_t depth,
                                                                   nk_size_t depth_padded, nk_size_t first_row,
                                                                   nk_f32_t *const query_gradient_rows[4]) {
    nk_f32_t *live_row = 0;
    for (nk_size_t row = 0; row < 4; row++) live_row = query_gradient_rows[row] ? query_gradient_rows[row] : live_row;
    if (!live_row) return;
    for (nk_size_t channel = 0; channel < depth_padded; channel += 64) {
        __mmask16 channel_m16[4], padded_m16[4], cell_m16[16];
        nk_size_t part_offsets[4], padded_offsets[4];
        nk_f32_t *cell_rows[16];
        __m512 accumulators_f32x16[16];
        for (nk_size_t part = 0; part < 4; part++) {
            nk_size_t const first = channel + part * 16;
            channel_m16[part] = first < depth ? nk_attention_channel_mask_skylake_(first, depth) : (__mmask16)0;
            padded_m16[part] = first < depth_padded ? (__mmask16)0xFFFF : (__mmask16)0;
            part_offsets[part] = first < depth ? part * 16 : 0;
            padded_offsets[part] = first < depth_padded ? part * 16 : 0;
        }
        // Dead rows read and write nothing through a zero mask over a live row
        for (nk_size_t cell = 0; cell < 16; cell++) {
            nk_f32_t *row = query_gradient_rows[cell / 4];
            cell_m16[cell] = row ? channel_m16[cell % 4] : (__mmask16)0;
            cell_rows[cell] = (row ? row : live_row) + channel + part_offsets[cell % 4];
            accumulators_f32x16[cell] = _mm512_maskz_loadu_ps(cell_m16[cell], cell_rows[cell]);
        }
        for (nk_size_t pair = pair_begin; pair < pair_end; pair++) {
            nk_u32_t const *key_pair = key_pairs + pair * depth_padded + channel;
            nk_u32_t const *gradients = score_gradient_pairs + pair * rows + first_row;
            __m512bh keys_bf16x32[4];
            for (nk_size_t part = 0; part < 4; part++)
                keys_bf16x32[part] = nk_m512bh_from_m512i_(
                    _mm512_maskz_loadu_epi32(padded_m16[part], key_pair + padded_offsets[part]));
            for (nk_size_t cell = 0; cell < 16; cell++)
                accumulators_f32x16[cell] = _mm512_dpbf16_ps(
                    accumulators_f32x16[cell], nk_m512bh_from_m512i_(_mm512_set1_epi32((int)gradients[cell / 4])),
                    keys_bf16x32[cell % 4]);
        }
        for (nk_size_t cell = 0; cell < 16; cell++)
            _mm512_mask_storeu_ps(cell_rows[cell], cell_m16[cell], accumulators_f32x16[cell]);
    }
}

/** Re-lays keys @p key_begin up to @p key_end of a Genoa plane into key pairs, channel by channel,
 *  the odd key past @p key_end zero. */
NUMKONG_INLINE void nk_attention_backward_key_pairs_bf16_genoa_(nk_bf16_t const *keys_plane, nk_size_t key_begin,
                                                                nk_size_t key_end, nk_size_t depth_padded,
                                                                nk_u32_t *key_pairs) {
    for (nk_size_t pair = 0; key_begin + 2 * pair < key_end; pair++) {
        nk_bf16_t const *first_row = keys_plane + (key_begin + 2 * pair) * depth_padded;
        int const second_live = key_begin + 2 * pair + 1 < key_end;
        for (nk_size_t channel = 0; channel < depth_padded; channel += 32)
            nk_attention_backward_pair_bf16x32_genoa_(
                _mm512_loadu_si512(first_row + channel),
                second_live ? _mm512_loadu_si512(first_row + depth_padded + channel) : _mm512_setzero_si512(),
                key_pairs + pair * depth_padded + channel);
    }
}

/** One staged block over keys @p range_begin up to @p range_end of the panel from @p key_begin:
 *  key tiles of Sᵀ, dPᵀ, weights, dV and dK, then dQ of every four rows over the band's key pairs.
 *  Block row @c i is flat row @p block_first + @c i of the task, whose dQ rows start at
 *  @p first_query_gradient, heads @c depth and tokens @p query_gradient_stride_floats apart. */
NUMKONG_INLINE void nk_attention_backward_block_genoa_(
    nk_bf16_t const *keys_plane, nk_bf16_t const *values_plane, nk_u32_t const *key_pairs,
    nk_attention_backward_block_bf16_genoa_t const *block, nk_size_t key_begin, nk_size_t range_begin,
    nk_size_t range_end, nk_size_t depth, nk_size_t live_rows, nk_size_t block_first, nk_size_t row_count,
    nk_f32_t scale, nk_f32_t scale2, nk_bf16_t *weights, nk_bf16_t *score_gradients, nk_u32_t *score_gradient_pairs,
    nk_f32_t *key_gradient_rows, nk_f32_t *value_gradient_rows, nk_size_t gradient_stride_floats,
    nk_f32_t *first_query_gradient, nk_size_t query_gradient_stride_floats, int finite_keys) {
    nk_size_t const rows = block->rows, tile_keys = nk_attention_backward_keys_genoa_k;
    int const finite_rows = nk_attention_backward_finite_bf16_genoa_(block->query_rows, 2 * rows * block->depth_padded);
    range_begin = key_begin + (range_begin - key_begin) / 2 * 2;
    for (nk_size_t tile_first = range_begin; tile_first < range_end; tile_first += tile_keys) {
        nk_size_t const tile_live = range_end - tile_first < tile_keys ? range_end - tile_first : tile_keys;
        nk_attention_backward_scores_bf16x32x2_genoa_(keys_plane, values_plane, tile_first, tile_live, depth, block,
                                                      scale, scale2, weights, score_gradients,
                                                      score_gradient_pairs + (tile_first - key_begin) / 2 * rows);
        if (!finite_rows && !nk_attention_backward_covered_serial_(block->visible_begin, block->visible_end, live_rows,
                                                                   tile_first, tile_first + tile_live))
            nk_attention_backward_keys_masked_bf16_genoa_(
                weights, score_gradients, rows, block, live_rows, tile_first, tile_live, depth,
                value_gradient_rows + tile_first * gradient_stride_floats,
                key_gradient_rows + tile_first * gradient_stride_floats, gradient_stride_floats);
        else
            nk_attention_backward_keys_bf16x32x2_genoa_(
                weights, score_gradients, rows, block, live_rows, tile_live, depth,
                value_gradient_rows + tile_first * gradient_stride_floats,
                key_gradient_rows + tile_first * gradient_stride_floats, gradient_stride_floats);
    }
    for (nk_size_t row = 0; row < live_rows; row += 4) {
        nk_f32_t *four_rows[4];
        for (nk_size_t offset = 0; offset < 4; offset++) {
            nk_size_t const flat = block_first + row + offset;
            four_rows[offset] = block->visible_begin[row + offset] < block->visible_end[row + offset]
                                    ? first_query_gradient + flat % row_count * query_gradient_stride_floats +
                                          flat / row_count * depth
                                    : 0;
        }
        // The fast dQ reads whole key pairs, so the check covers the range rounded up to a pair
        if (!finite_keys &&
            !nk_attention_backward_covered_serial_(block->visible_begin + row, block->visible_end + row, 4, range_begin,
                                                   key_begin + nk_size_round_up_to_multiple_(range_end - key_begin, 2)))
            nk_attention_backward_queries_masked_bf16_genoa_(keys_plane, 0, score_gradient_pairs, key_begin,
                                                             range_begin, range_end, block, depth, row, four_rows);
        else
            nk_attention_backward_queries_bf16x32x4_genoa_(
                key_pairs, score_gradient_pairs, (range_begin - key_begin) / 2,
                nk_size_divide_round_up_(range_end - key_begin, 2), rows, depth, block->depth_padded, row, four_rows);
    }
}

/**
 *  @brief BF16 attention backward with @c vdpbf16ps straight from the Genoa pack.
 *
 *  Per task and 512-key panel, K is re-laid once into key pairs for dQ; blocks of 32 rows over the
 *  task's heads and rows stage their operands, then per key tile of their band take Sᵀ and dPᵀ, the
 *  weights, and dV and dK over the block's row pairs, and finally dQ over the band's key pairs.
 */
NUMKONG_INLINE void nk_attention_backward_bf16_genoa_(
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
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32), rows = nk_attention_backward_rows_genoa_k;
    nk_size_t const tile_keys = nk_attention_backward_keys_genoa_k;
    nk_size_t const panel = nk_attention_panel_genoa_k + tile_keys;
    nk_size_t const gradient_stride_floats = key_value_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const query_gradient_stride_floats = query_gradient_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_;
    nk_u32_t *key_pairs = (nk_u32_t *)workspace;
    nk_byte_t *block_scratch = workspace + panel * depth_padded * sizeof(nk_bf16_t);
    nk_f32_t const *output_rows[nk_attention_backward_rows_genoa_k];
    nk_attention_backward_block_bf16_genoa_t const block = nk_attention_backward_block_bf16_genoa_(
        block_scratch, rows, depth_padded, output_rows);
    nk_bf16_t *weights = (nk_bf16_t *)(block_scratch +
                                       nk_attention_backward_block_bytes_bf16_genoa_(rows, depth_padded));
    nk_bf16_t *score_gradients = weights + tile_keys * rows;
    nk_u32_t *score_gradient_pairs = (nk_u32_t *)(score_gradients + tile_keys * rows);
    if (tasks_end > segment_count * key_value_head_count) tasks_end = segment_count * key_value_head_count;
    for (nk_size_t task_index = tasks_begin; task_index < tasks_end; task_index++) {
        nk_size_t const segment_index = task_index / key_value_head_count,
                        key_value_head_index = task_index % key_value_head_count;
        nk_size_t const slot_positions = nk_attention_pack_slot_serial_(key_offsets, segment_index);
        nk_bf16_t const *keys_plane = (nk_bf16_t const *)(payload_base + payload_offsets[segment_index]) +
                                      key_value_head_index * slot_positions * depth_padded;
        nk_bf16_t const *values_plane = keys_plane + key_value_head_count * slot_positions * depth_padded;
        nk_size_t const position_count = key_lengths[segment_index];
        nk_size_t const row_count = query_offsets[segment_index + 1] - query_offsets[segment_index];
        nk_i64_t const first_position = nk_attention_first_position_serial_(row_count, position_count);
        nk_size_t const first_gradient = key_offsets[segment_index] * gradient_stride_floats +
                                         key_value_head_index * depth;
        nk_attention_backward_zero_skylake_(key_value_packed, query_gradient, key_gradient, value_gradient, head_count,
                                            depth, query_offsets, query_gradient_stride, key_value_gradient_stride,
                                            task_index);
        for (nk_size_t key_begin = 0; key_begin < position_count; key_begin += nk_attention_panel_genoa_k) {
            nk_size_t const key_end = position_count - key_begin < nk_attention_panel_genoa_k
                                          ? position_count
                                          : key_begin + nk_attention_panel_genoa_k;
            nk_attention_backward_key_pairs_bf16_genoa_(keys_plane, key_begin, key_end, depth_padded, key_pairs);
            int const finite_keys = nk_attention_backward_finite_bf16_genoa_(keys_plane + key_begin * depth_padded,
                                                                             (key_end - key_begin) * depth_padded);
            for (nk_size_t block_first = 0; block_first < head_group_size * row_count; block_first += rows) {
                nk_size_t const live_rows = head_group_size * row_count - block_first < rows
                                                ? head_group_size * row_count - block_first
                                                : rows;
                nk_size_t range_begin, range_end;
                nk_attention_backward_rows_bf16_genoa_(
                    &block, queries, output, output_gradient, log_sum_exp, head_count, depth, query_stride,
                    output_stride, query_offsets[segment_index], key_value_head_index * head_group_size, row_count,
                    first_position, position_count, band, block_first, live_rows, key_begin, key_end, &range_begin,
                    &range_end);
                if (range_begin >= range_end) continue;
                nk_f32_t *first_query_gradient = query_gradient +
                                                 query_offsets[segment_index] * query_gradient_stride_floats +
                                                 key_value_head_index * head_group_size * depth;
                nk_attention_backward_block_genoa_(
                    keys_plane, values_plane, key_pairs, &block, key_begin, range_begin, range_end, depth, live_rows,
                    block_first, row_count, scale, scale2, weights, score_gradients, score_gradient_pairs,
                    key_gradient + first_gradient, value_gradient + first_gradient, gradient_stride_floats,
                    first_query_gradient, query_gradient_stride_floats, finite_keys);
            }
        }
    }
}

/** Adds the panels of one E4M3 query row, keys from @p key_begin up to @p key_end, into
 *  @p output_row: narrowing @p query_source into @p query_row a depth chunk at a time, scoring
 *  each panel into @p scores and rounding its weights once to F16, with the online maximum and
 *  sum in @p running_max2 and @p running_sum. */
NUMKONG_INLINE void nk_attention_sweep_panels_e4m3_genoa_(nk_byte_t const *query_source, nk_bf16_t *query_row,
                                                          nk_f32_t *scores, nk_bf16_t const *keys_plane,
                                                          nk_bf16_t const *values_plane, nk_size_t key_begin,
                                                          nk_size_t key_end, nk_size_t depth, nk_size_t depth_padded,
                                                          nk_f32_t scale2, nk_f32_t *running_max2,
                                                          nk_f32_t *running_sum, nk_f32_t *output_row) {
    nk_size_t const panel_width = nk_attention_panel_genoa_k;
    for (nk_size_t panel_start = key_begin; panel_start < key_end; panel_start += panel_width) {
        nk_size_t const panel_length = (panel_start + panel_width <= key_end) ? panel_width : (key_end - panel_start);
        nk_size_t position_idx = 0;
        for (; position_idx < panel_length; position_idx += 16)
            _mm512_store_ps(scores + position_idx, _mm512_setzero_ps());
        for (nk_size_t chunk_start = 0; chunk_start < depth_padded; chunk_start += nk_attention_depth_chunk_genoa_k) {
            nk_size_t const chunk_padded = depth_padded - chunk_start < nk_attention_depth_chunk_genoa_k
                                               ? depth_padded - chunk_start
                                               : nk_attention_depth_chunk_genoa_k;
            nk_attention_narrow_e4m3_genoa_(query_source + chunk_start * sizeof(nk_e4m3_t), query_row,
                                            depth - chunk_start < chunk_padded ? depth - chunk_start : chunk_padded,
                                            chunk_padded);
            nk_attention_scores_chunk_genoa_(query_row, scores, keys_plane + panel_start * depth_padded + chunk_start,
                                             panel_length, chunk_padded, depth_padded);
        }

        nk_f32_t const correction = nk_attention_softmax_panel_skylake_(scores, panel_length, scale2, running_max2,
                                                                        running_sum);
        nk_attention_scale_row_skylake_(output_row, depth, correction);
        nk_attention_round_weights_f16_genoa_(scores, panel_length);
        nk_attention_weighted_sum_genoa_(output_row, scores, values_plane + panel_start * depth_padded, panel_length,
                                         depth, depth_padded);
    }
}

/** E4M3 attention core over BF16 planes: per query row, panel-flash with an exact online
 *  correction; scores use @c vdpbf16ps with four KV rows in flight. */
NUMKONG_INLINE void nk_attention_packed_e4m3_genoa_(                                                 //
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
    nk_byte_t const *payload_base = (nk_byte_t const *)key_value_packed + sizeof(*header) +
                                    nk_attention_pack_directory_size_(segment_count);
    nk_size_t const output_stride_floats = output_stride / sizeof(nk_f32_t);
    nk_size_t const head_group_size = head_count / key_value_head_count;
    nk_size_t const depth_padded = nk_size_round_up_to_multiple_(depth, 32);
    nk_f32_t const scale2 = scale * NUMKONG_F32_LOG2E_; // softmax(x) = softmax₂(x · log₂e)

    nk_size_t const grid_begin = query_offsets[0] * head_count, grid_end = query_offsets[segment_count] * head_count;
    if (tasks_begin < grid_begin) tasks_begin = grid_begin;
    if (tasks_end > grid_end) tasks_end = grid_end;

    nk_align_(64) nk_bf16_t query_row[nk_attention_depth_chunk_genoa_k];
    nk_align_(64) nk_f32_t scores[nk_attention_panel_genoa_k];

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
            nk_size_t const plane_values = slot_positions * depth_padded;
            nk_bf16_t const *keys_plane = (nk_bf16_t const *)(payload_base + payload_offsets[segment_idx]) +
                                          (head_idx / head_group_size) * plane_values;
            nk_bf16_t const *values_plane = keys_plane + key_value_head_count * plane_values;

            for (nk_size_t row_idx = row_begin; row_idx < row_end; row_idx++) {
                nk_byte_t const *query_source = (nk_byte_t const *)queries + (query_first + row_idx) * query_stride +
                                                head_idx * depth * sizeof(nk_e4m3_t);
                nk_size_t const token = query_first + row_idx;
                nk_f32_t *output_row = output + token * output_stride_floats + head_idx * depth;
                nk_attention_zero_row_skylake_(output_row, depth);
                nk_f32_t running_max2 = NUMKONG_F32_MIN, running_sum = 0;
                nk_size_t key_begin, key_end;
                nk_diagonal_band_row_range_(band, first_position + (nk_i64_t)row_idx, position_count, &key_begin,
                                            &key_end);

                nk_attention_sweep_panels_e4m3_genoa_(query_source, query_row, scores, keys_plane, values_plane,
                                                      key_begin, key_end, depth, depth_padded, scale2, &running_max2,
                                                      &running_sum, output_row);

                nk_attention_scale_row_skylake_(output_row, depth, running_sum > 0 ? 1 / running_sum : 0);
                if (log_sum_exp)
                    log_sum_exp[token * head_count + head_idx] = nk_attention_log_sum_exp_serial_(running_max2,
                                                                                                  running_sum);
            }
        }
    }
}

NUMKONG_API nk_status_t nk_attention_pack_size_bf16_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_BF16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_size_genoa_(key_value_head_count, depth, token_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_bf16_genoa(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_bf16_genoa(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_bf16_genoa_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                  key_stride, value_stride, key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_bf16_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_bf16_t const *keys, nk_size_t key_stride,
                                                       nk_bf16_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_genoa_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_bf16_genoa_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                    tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_bf16_genoa(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_bf16_genoa(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_genoa_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_bf16_genoa_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                    depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                    tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_bf16_genoa(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_bf16_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t const *output, nk_f32_t const *output_gradient,
    nk_size_t output_stride, nk_f32_t const *log_sum_exp, nk_f32_t *query_gradient, nk_size_t query_gradient_stride,
    nk_f32_t *key_gradient, nk_f32_t *value_gradient, nk_size_t key_value_gradient_stride, nk_size_t tasks_begin,
    nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_genoa_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_genoa_(depth);
    if (!workspace || workspace_bytes < rows_bytes) return nk_unexpected_dimensions_k;
    if ((nk_size_t)workspace % sizeof(nk_f32_t)) return nk_misaligned_k;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_backward_bf16_genoa_(queries, key_value_packed, output, output_gradient, log_sum_exp, query_gradient,
                                      key_gradient, value_gradient, head_count, depth, query_offsets, query_stride,
                                      output_stride, query_gradient_stride, key_value_gradient_stride, scale, band,
                                      tasks_begin, tasks_end, (nk_byte_t *)workspace);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_gradients_workspace_bf16_genoa(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_size_t query_token_count,
    nk_size_t keys_before, nk_size_t keys_after, nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(query_token_count), nk_unused_(keys_before),
        nk_unused_(keys_after), nk_unused_(stream);
    nk_size_t const rows_bytes = nk_attention_backward_bytes_bf16_genoa_(depth);
    nk_workspace_fill_device_(workspace, rows_bytes, rows_bytes, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_pack_size_e4m3_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                          nk_size_t token_count, nk_size_t segment_count,
                                                          nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_E4M3) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_attention_pack_size_genoa_(key_value_head_count, depth, token_count, segment_count);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_attention_packed_shape_e4m3_genoa(void const *key_value_packed,
                                                             nk_size_t *key_value_head_count, nk_size_t *depth,
                                                             nk_size_t *segments, nk_u32_t const **key_offsets,
                                                             nk_u32_t const **key_lengths, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    if (!nk_attention_packed_by_(key_value_packed, nk_cap_cpus_k)) return nk_pack_mismatch_k;
    return nk_attention_packed_shape_(key_value_packed, key_value_packed, key_value_head_count, depth, segments,
                                      key_offsets, key_lengths);
}

NUMKONG_API nk_status_t nk_attention_pack_e4m3_genoa(nk_size_t key_value_head_count, nk_size_t depth,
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
    nk_attention_pack_e4m3_genoa_(keys, values, key_value_head_count, depth, key_offsets, key_lengths, segment_count,
                                  key_stride, value_stride, key_value_packed, tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_append_e4m3_genoa(nk_size_t key_value_head_count, nk_size_t depth,
                                                       nk_u32_t const *append_counts, nk_size_t segment_count,
                                                       nk_e4m3_t const *keys, nk_size_t key_stride,
                                                       nk_e4m3_t const *values, nk_size_t value_stride,
                                                       void *key_value_packed, nk_size_t tasks_begin,
                                                       nk_size_t tasks_end, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const validation = nk_attention_append_validate_(key_value_packed, key_value_head_count, depth,
                                                                 segment_count, tasks_begin, tasks_end, nk_cap_genoa_k);
    if (validation != nk_success_k) return validation;
    nk_attention_append_e4m3_genoa_(keys, values, append_counts, key_stride, value_stride, key_value_packed,
                                    tasks_begin, tasks_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_workspace_e4m3_genoa(nk_size_t head_count, nk_size_t key_value_head_count,
                                                                 nk_size_t depth, nk_size_t query_token_count,
                                                                 nk_size_t keys_before, nk_size_t keys_after,
                                                                 nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(head_count), nk_unused_(key_value_head_count), nk_unused_(depth), nk_unused_(query_token_count),
        nk_unused_(keys_before), nk_unused_(keys_after), nk_unused_(stream);
    nk_workspace_fill_device_(workspace, 0, 0, 0);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_attention_packed_e4m3_genoa(
    nk_size_t head_count, nk_size_t key_value_head_count, nk_size_t depth, nk_u32_t const *query_offsets,
    nk_size_t query_token_count, nk_f32_t scale, nk_size_t keys_before, nk_size_t keys_after, nk_e4m3_t const *queries,
    nk_size_t query_stride, void const *key_value_packed, nk_f32_t *output, nk_size_t output_stride,
    nk_f32_t *log_sum_exp, nk_size_t tasks_begin, nk_size_t tasks_end, void *workspace, nk_size_t workspace_bytes,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    if (stream) return nk_device_memory_mismatch_k;
    nk_status_t const checked = nk_attention_packed_validate_(
        key_value_packed, nk_cap_genoa_k, head_count, key_value_head_count, depth, query_offsets, query_token_count);
    if (checked != nk_success_k) return checked;
    nk_diagonal_band_t const band = {keys_before, keys_after};
    nk_attention_packed_e4m3_genoa_(queries, key_value_packed, output, log_sum_exp, head_count, key_value_head_count,
                                    depth, query_offsets, query_stride, output_stride, scale, band, tasks_begin,
                                    tasks_end);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_ATTENTION

#endif // NUMKONG_TARGET_GENOA

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_GENOA_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_ATTENTION_GENOA_H
