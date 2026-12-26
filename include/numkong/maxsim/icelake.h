/**
 *  @file include/numkong/maxsim/icelake.h
 *  @author Ash Vardanian
 *  @date February 28, 2026
 *  @brief SIMD-accelerated MaxSim, ColBERT late-interaction, for Ice Lake.
 *
 *  @sa c/numkong/maxsim.h
 *
 *  Uses AVX-512 VNNI (VPDPBUSD) for coarse i8 screening. The coarse dots kernel and reduce helper
 *  are shared with genoa.h — genoa.h imports them from this file for its bf16 compute path.
 *
 *  VPDPBUSD computes 4 groups of (u8 × i8) → i32 per 128-bit lane, processing 64 i8 pairs per ZMM
 *  register operation. Bias correction via XOR with 0x80 converts signed queries to unsigned, then
 *  subtracts 128 * sum(document_i8) after the depth loop.
 *
 *  4x4 register tiling: 4 queries × 4 documents = 16 ZMM accumulators per depth loop.
 *  Each document load is amortized across 4 VPDPBUSDs, and each query load across 4 documents.
 *
 *  @verbatim
 *  Intrinsic            Instruction  Icelake   Genoa
 *  _mm512_dpbusd_epi32  VPDPBUSD     5cy @ p0  4cy @ p01
 *  @endverbatim
 */
#ifndef NUMKONG_MAXSIM_ICELAKE_H
#define NUMKONG_MAXSIM_ICELAKE_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_ICELAKE_

#include "numkong/types.h"          // `nk_f32_t`
#include "numkong/maxsim/serial.h"  // `nk_maxsim_packed_header_t`
#include "numkong/dot/skylake.h"    // `nk_dot_f32_through_f64_skylake_`, `nk_dot_f16_through_f32_skylake_`
#include "numkong/reduce/skylake.h" // `nk_reduce_add_f32x16_skylake_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(                                                                        \
    __attribute__((target("avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512vnni,f16c,fma,bmi,bmi2"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512vnni", "f16c", "fma", "bmi", "bmi2")
#endif

#pragma region Coarse Dots

/** Reduces 4 ZMM i32x16 accumulators to a single __m128i with 4 horizontal sums. */
NUMKONG_INLINE __m128i nk_maxsim_reduce_i32x16x4_icelake_(      //
    __m512i accumulator_a_i32x16, __m512i accumulator_b_i32x16, //
    __m512i accumulator_c_i32x16, __m512i accumulator_d_i32x16) {
    // 16 → 8 (extract high 256-bit half and add to low half)
    __m256i sum_a_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(accumulator_a_i32x16),
                                           _mm512_extracti32x8_epi32(accumulator_a_i32x16, 1));
    __m256i sum_b_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(accumulator_b_i32x16),
                                           _mm512_extracti32x8_epi32(accumulator_b_i32x16, 1));
    __m256i sum_c_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(accumulator_c_i32x16),
                                           _mm512_extracti32x8_epi32(accumulator_c_i32x16, 1));
    __m256i sum_d_i32x8 = _mm256_add_epi32(_mm512_castsi512_si256(accumulator_d_i32x16),
                                           _mm512_extracti32x8_epi32(accumulator_d_i32x16, 1));
    // 8 → 4 (extract high 128-bit half and add to low half)
    __m128i sum_a_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_a_i32x8), _mm256_extracti128_si256(sum_a_i32x8, 1));
    __m128i sum_b_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_b_i32x8), _mm256_extracti128_si256(sum_b_i32x8, 1));
    __m128i sum_c_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_c_i32x8), _mm256_extracti128_si256(sum_c_i32x8, 1));
    __m128i sum_d_i32x4 = _mm_add_epi32(_mm256_castsi256_si128(sum_d_i32x8), _mm256_extracti128_si256(sum_d_i32x8, 1));
    // 4x4 transpose + reduce → [sum_a, sum_b, sum_c, sum_d]
    __m128i transpose_ab_low_i32x4 = _mm_unpacklo_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_low_i32x4 = _mm_unpacklo_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i transpose_ab_high_i32x4 = _mm_unpackhi_epi32(sum_a_i32x4, sum_b_i32x4);
    __m128i transpose_cd_high_i32x4 = _mm_unpackhi_epi32(sum_c_i32x4, sum_d_i32x4);
    __m128i sum_lane_0_i32x4 = _mm_unpacklo_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i sum_lane_1_i32x4 = _mm_unpackhi_epi64(transpose_ab_low_i32x4, transpose_cd_low_i32x4);
    __m128i sum_lane_2_i32x4 = _mm_unpacklo_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    __m128i sum_lane_3_i32x4 = _mm_unpackhi_epi64(transpose_ab_high_i32x4, transpose_cd_high_i32x4);
    return _mm_add_epi32(_mm_add_epi32(sum_lane_0_i32x4, sum_lane_1_i32x4),
                         _mm_add_epi32(sum_lane_2_i32x4, sum_lane_3_i32x4));
}

/** Coarse i8 kernel for Ice Lake / Genoa: AVX-512 VNNI VPDPBUSD
 *  with an XOR-0x80 bias and a 128 × sum_quantized correction. */
NUMKONG_INLINE void nk_maxsim_coarse_dots_icelake_(      //
    nk_i8_t const *query_i8, nk_i8_t const *document_i8, //
    nk_i32_t const *sums, nk_size_t sums_stride,         //
    nk_size_t query_count, nk_size_t document_count,     //
    nk_size_t depth_i8_padded, nk_i32_t *dots) {

    __m512i const xor_mask_u8x64 = _mm512_set1_epi8((char)0x80);

    // Primary path: 4-query grouping
    nk_size_t query_block_start_index = 0;
    for (; query_block_start_index + 4 <= query_count; query_block_start_index += 4) {
        // 4x4 document blocking
        nk_size_t document_block_start_index = 0;
        for (; document_block_start_index + 4 <= document_count; document_block_start_index += 4) {
            __m512i accumulator_tiles_i32x16[4][4];
            for (nk_size_t query_tile_index = 0; query_tile_index < 4; query_tile_index++)
                for (nk_size_t document_tile_index = 0; document_tile_index < 4; document_tile_index++)
                    accumulator_tiles_i32x16[query_tile_index][document_tile_index] = _mm512_setzero_si512();

            for (nk_size_t depth_index = 0; depth_index < depth_i8_padded; depth_index += 64) {
                __m512i query_biased_0_u8x64 = _mm512_xor_si512(
                    _mm512_loadu_si512(
                        (__m512i const *)(query_i8 + (query_block_start_index + 0) * depth_i8_padded + depth_index)),
                    xor_mask_u8x64);
                __m512i query_biased_1_u8x64 = _mm512_xor_si512(
                    _mm512_loadu_si512(
                        (__m512i const *)(query_i8 + (query_block_start_index + 1) * depth_i8_padded + depth_index)),
                    xor_mask_u8x64);
                __m512i query_biased_2_u8x64 = _mm512_xor_si512(
                    _mm512_loadu_si512(
                        (__m512i const *)(query_i8 + (query_block_start_index + 2) * depth_i8_padded + depth_index)),
                    xor_mask_u8x64);
                __m512i query_biased_3_u8x64 = _mm512_xor_si512(
                    _mm512_loadu_si512(
                        (__m512i const *)(query_i8 + (query_block_start_index + 3) * depth_i8_padded + depth_index)),
                    xor_mask_u8x64);

                __m512i document_i8x64;

                document_i8x64 = _mm512_loadu_si512(
                    (__m512i const *)(document_i8 + (document_block_start_index + 0) * depth_i8_padded + depth_index));
                accumulator_tiles_i32x16[0][0] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[0][0],
                                                                     query_biased_0_u8x64, document_i8x64);
                accumulator_tiles_i32x16[1][0] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[1][0],
                                                                     query_biased_1_u8x64, document_i8x64);
                accumulator_tiles_i32x16[2][0] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[2][0],
                                                                     query_biased_2_u8x64, document_i8x64);
                accumulator_tiles_i32x16[3][0] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[3][0],
                                                                     query_biased_3_u8x64, document_i8x64);

                document_i8x64 = _mm512_loadu_si512(
                    (__m512i const *)(document_i8 + (document_block_start_index + 1) * depth_i8_padded + depth_index));
                accumulator_tiles_i32x16[0][1] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[0][1],
                                                                     query_biased_0_u8x64, document_i8x64);
                accumulator_tiles_i32x16[1][1] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[1][1],
                                                                     query_biased_1_u8x64, document_i8x64);
                accumulator_tiles_i32x16[2][1] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[2][1],
                                                                     query_biased_2_u8x64, document_i8x64);
                accumulator_tiles_i32x16[3][1] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[3][1],
                                                                     query_biased_3_u8x64, document_i8x64);

                document_i8x64 = _mm512_loadu_si512(
                    (__m512i const *)(document_i8 + (document_block_start_index + 2) * depth_i8_padded + depth_index));
                accumulator_tiles_i32x16[0][2] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[0][2],
                                                                     query_biased_0_u8x64, document_i8x64);
                accumulator_tiles_i32x16[1][2] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[1][2],
                                                                     query_biased_1_u8x64, document_i8x64);
                accumulator_tiles_i32x16[2][2] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[2][2],
                                                                     query_biased_2_u8x64, document_i8x64);
                accumulator_tiles_i32x16[3][2] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[3][2],
                                                                     query_biased_3_u8x64, document_i8x64);

                document_i8x64 = _mm512_loadu_si512(
                    (__m512i const *)(document_i8 + (document_block_start_index + 3) * depth_i8_padded + depth_index));
                accumulator_tiles_i32x16[0][3] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[0][3],
                                                                     query_biased_0_u8x64, document_i8x64);
                accumulator_tiles_i32x16[1][3] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[1][3],
                                                                     query_biased_1_u8x64, document_i8x64);
                accumulator_tiles_i32x16[2][3] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[2][3],
                                                                     query_biased_2_u8x64, document_i8x64);
                accumulator_tiles_i32x16[3][3] = _mm512_dpbusd_epi32(accumulator_tiles_i32x16[3][3],
                                                                     query_biased_3_u8x64, document_i8x64);
            }

            __m128i query_0_coarse_dots_i32x4 = nk_maxsim_reduce_i32x16x4_icelake_(
                accumulator_tiles_i32x16[0][0], accumulator_tiles_i32x16[0][1], accumulator_tiles_i32x16[0][2],
                accumulator_tiles_i32x16[0][3]);
            __m128i query_1_coarse_dots_i32x4 = nk_maxsim_reduce_i32x16x4_icelake_(
                accumulator_tiles_i32x16[1][0], accumulator_tiles_i32x16[1][1], accumulator_tiles_i32x16[1][2],
                accumulator_tiles_i32x16[1][3]);
            __m128i query_2_coarse_dots_i32x4 = nk_maxsim_reduce_i32x16x4_icelake_(
                accumulator_tiles_i32x16[2][0], accumulator_tiles_i32x16[2][1], accumulator_tiles_i32x16[2][2],
                accumulator_tiles_i32x16[2][3]);
            __m128i query_3_coarse_dots_i32x4 = nk_maxsim_reduce_i32x16x4_icelake_(
                accumulator_tiles_i32x16[3][0], accumulator_tiles_i32x16[3][1], accumulator_tiles_i32x16[3][2],
                accumulator_tiles_i32x16[3][3]);

            __m128i bias_correction_i32x4 = _mm_set_epi32(128 * sums[(document_block_start_index + 3) * sums_stride],
                                                          128 * sums[(document_block_start_index + 2) * sums_stride],
                                                          128 * sums[(document_block_start_index + 1) * sums_stride],
                                                          128 * sums[(document_block_start_index + 0) * sums_stride]);
            query_0_coarse_dots_i32x4 = _mm_sub_epi32(query_0_coarse_dots_i32x4, bias_correction_i32x4);
            query_1_coarse_dots_i32x4 = _mm_sub_epi32(query_1_coarse_dots_i32x4, bias_correction_i32x4);
            query_2_coarse_dots_i32x4 = _mm_sub_epi32(query_2_coarse_dots_i32x4, bias_correction_i32x4);
            query_3_coarse_dots_i32x4 = _mm_sub_epi32(query_3_coarse_dots_i32x4, bias_correction_i32x4);

            nk_i32_t *dots_row = dots + query_block_start_index * document_count + document_block_start_index;
            _mm_storeu_si128((__m128i *)(dots_row + 0 * document_count), query_0_coarse_dots_i32x4);
            _mm_storeu_si128((__m128i *)(dots_row + 1 * document_count), query_1_coarse_dots_i32x4);
            _mm_storeu_si128((__m128i *)(dots_row + 2 * document_count), query_2_coarse_dots_i32x4);
            _mm_storeu_si128((__m128i *)(dots_row + 3 * document_count), query_3_coarse_dots_i32x4);
        }

        // Document tail: 4Q × 1D
        for (nk_size_t document_index = document_block_start_index; document_index < document_count; document_index++) {
            nk_i8_t const *document_i8_row = document_i8 + document_index * depth_i8_padded;

            __m512i accumulator_0_i32x16 = _mm512_setzero_si512();
            __m512i accumulator_1_i32x16 = _mm512_setzero_si512();
            __m512i accumulator_2_i32x16 = _mm512_setzero_si512();
            __m512i accumulator_3_i32x16 = _mm512_setzero_si512();

            for (nk_size_t depth_index = 0; depth_index < depth_i8_padded; depth_index += 64) {
                __m512i document_i8x64 = _mm512_loadu_si512((__m512i const *)(document_i8_row + depth_index));

                accumulator_0_i32x16 = _mm512_dpbusd_epi32(
                    accumulator_0_i32x16,
                    _mm512_xor_si512(
                        _mm512_loadu_si512((
                            __m512i const *)(query_i8 + (query_block_start_index + 0) * depth_i8_padded + depth_index)),
                        xor_mask_u8x64),
                    document_i8x64);
                accumulator_1_i32x16 = _mm512_dpbusd_epi32(
                    accumulator_1_i32x16,
                    _mm512_xor_si512(
                        _mm512_loadu_si512((
                            __m512i const *)(query_i8 + (query_block_start_index + 1) * depth_i8_padded + depth_index)),
                        xor_mask_u8x64),
                    document_i8x64);
                accumulator_2_i32x16 = _mm512_dpbusd_epi32(
                    accumulator_2_i32x16,
                    _mm512_xor_si512(
                        _mm512_loadu_si512((
                            __m512i const *)(query_i8 + (query_block_start_index + 2) * depth_i8_padded + depth_index)),
                        xor_mask_u8x64),
                    document_i8x64);
                accumulator_3_i32x16 = _mm512_dpbusd_epi32(
                    accumulator_3_i32x16,
                    _mm512_xor_si512(
                        _mm512_loadu_si512((
                            __m512i const *)(query_i8 + (query_block_start_index + 3) * depth_i8_padded + depth_index)),
                        xor_mask_u8x64),
                    document_i8x64);
            }

            nk_i32_t bias_correction_i32 = 128 * sums[document_index * sums_stride];
            nk_i32_t *dots_column = dots + query_block_start_index * document_count + document_index;
            dots_column[0 * document_count] = _mm512_reduce_add_epi32(accumulator_0_i32x16) - bias_correction_i32;
            dots_column[1 * document_count] = _mm512_reduce_add_epi32(accumulator_1_i32x16) - bias_correction_i32;
            dots_column[2 * document_count] = _mm512_reduce_add_epi32(accumulator_2_i32x16) - bias_correction_i32;
            dots_column[3 * document_count] = _mm512_reduce_add_epi32(accumulator_3_i32x16) - bias_correction_i32;
        }
    }

    // Query tail: 1Q × 1D
    for (nk_size_t query_index = query_block_start_index; query_index < query_count; query_index++) {
        nk_i8_t const *query_i8_row = query_i8 + query_index * depth_i8_padded;

        for (nk_size_t document_index = 0; document_index < document_count; document_index++) {
            nk_i8_t const *document_i8_row = document_i8 + document_index * depth_i8_padded;
            __m512i accumulator_i32x16 = _mm512_setzero_si512();

            for (nk_size_t depth_index = 0; depth_index < depth_i8_padded; depth_index += 64) {
                __m512i document_i8x64 = _mm512_loadu_si512((__m512i const *)(document_i8_row + depth_index));
                __m512i query_biased_u8x64 = _mm512_xor_si512(
                    _mm512_loadu_si512((__m512i const *)(query_i8_row + depth_index)), xor_mask_u8x64);
                accumulator_i32x16 = _mm512_dpbusd_epi32(accumulator_i32x16, query_biased_u8x64, document_i8x64);
            }

            dots[query_index * document_count + document_index] = _mm512_reduce_add_epi32(accumulator_i32x16) -
                                                                  128 * sums[document_index * sums_stride];
        }
    }
}

NUMKONG_INLINE nk_f64_t nk_maxsim_refine_f32_icelake_(void const *query, void const *document, nk_size_t depth) {
    nk_f64_t dot;
    nk_dot_f32_through_f64_skylake_((nk_f32_t const *)query, (nk_f32_t const *)document, depth, &dot);
    return dot;
}

NUMKONG_INLINE nk_f32_t nk_maxsim_refine_f16_icelake_(void const *query, void const *document, nk_size_t depth) {
    nk_f32_t dot;
    nk_dot_f16_through_f32_skylake_((nk_f16_t const *)query, (nk_f16_t const *)document, depth, &dot);
    return dot;
}

#pragma endregion Coarse Dots

#pragma region Packing

/*  Pack helpers: pass 1 reads the source once, copies it into the original row and measures it;
 *  pass 2 quantizes from that original row. Codes are summed with VPDPBUSD against ones and stored
 *  in blocks of 64 that sit @p quantized_block_stride bytes apart, so AMX packs can write them
 *  straight into tile rows. */

/** Quantizes 16 F32 values by true division with @p scale_f32x16, rounding half away from zero and
 *  clamping to ±127. */
NUMKONG_INLINE __m512i nk_maxsim_quantize_f32x16_icelake_(__m512 values_f32x16, __m512 scale_f32x16) {
    __m512 const scaled_f32x16 = _mm512_div_ps(values_f32x16, scale_f32x16);
    __m512 const half_f32x16 = _mm512_or_ps(_mm512_and_ps(scaled_f32x16, _mm512_set1_ps(-0.0f)), _mm512_set1_ps(0.5f));
    __m512i const rounded_i32x16 = _mm512_cvttps_epi32(_mm512_add_ps(scaled_f32x16, half_f32x16));
    return _mm512_max_epi32(_mm512_min_epi32(rounded_i32x16, _mm512_set1_epi32(127)), _mm512_set1_epi32(-127));
}

/** Accumulates two vectors of 16 F32 values into the running absolute maximum, skipping NaNs, and
 *  into an F32 sum of squares each. */
NUMKONG_INLINE void nk_maxsim_measure_f32x16x2_icelake_(__m512 first_f32x16, __m512 second_f32x16,
                                                        __m512 *absmax_f32x16, __m512 *sumsq_first_f32x16,
                                                        __m512 *sumsq_second_f32x16) {
    *absmax_f32x16 = _mm512_max_ps(_mm512_abs_ps(first_f32x16), *absmax_f32x16);
    *absmax_f32x16 = _mm512_max_ps(_mm512_abs_ps(second_f32x16), *absmax_f32x16);
    *sumsq_first_f32x16 = _mm512_fmadd_ps(first_f32x16, first_f32x16, *sumsq_first_f32x16);
    *sumsq_second_f32x16 = _mm512_fmadd_ps(second_f32x16, second_f32x16, *sumsq_second_f32x16);
}

/** Accumulates 16 F32 values into the running absolute maximum, skipping NaNs, and into an F64
 *  sum of squares, each square exact in F64. */
NUMKONG_INLINE void nk_maxsim_measure_f32x16_icelake_(__m512 values_f32x16, __m512 *absmax_f32x16,
                                                      __m512d *sumsq_low_f64x8, __m512d *sumsq_high_f64x8) {
    *absmax_f32x16 = _mm512_max_ps(_mm512_abs_ps(values_f32x16), *absmax_f32x16);
    __m512d const low_f64x8 = _mm512_cvtps_pd(_mm512_castps512_ps256(values_f32x16));
    __m512d const high_f64x8 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(values_f32x16, 1));
    *sumsq_low_f64x8 = _mm512_fmadd_pd(low_f64x8, low_f64x8, *sumsq_low_f64x8);
    *sumsq_high_f64x8 = _mm512_fmadd_pd(high_f64x8, high_f64x8, *sumsq_high_f64x8);
}

/** BF16 subnormals are integer multiples of 2⁻¹³³, even when the FPU flushes them to zero. */
NUMKONG_INLINE __m512 nk_maxsim_rebase_bf16x16_icelake_(__m256i raw_bf16x16, int tiny) {
    __m512 const values_f32x16 = nk_bf16x16_to_f32x16_skylake_(raw_bf16x16);
    if (!tiny) return _mm512_mul_ps(values_f32x16, _mm512_set1_ps(0x1p-96f));
    __m512i const magnitude_i32x16 = _mm512_cvtepu16_epi32(_mm256_and_si256(raw_bf16x16, _mm256_set1_epi16(0x7FFF)));
    __mmask16 const subnormal_m16 = _mm512_cmplt_epi32_mask(magnitude_i32x16, _mm512_set1_epi32(128));
    __m512 const sign_f32x16 = _mm512_and_ps(values_f32x16, _mm512_set1_ps(-0.0f));
    return _mm512_mask_mul_ps(_mm512_mul_ps(values_f32x16, _mm512_set1_ps(0x1p96f)), subnormal_m16,
                              _mm512_cvtepi32_ps(magnitude_i32x16),
                              _mm512_or_ps(sign_f32x16, _mm512_set1_ps(0x1p-37f)));
}

NUMKONG_INLINE __m512i nk_maxsim_rebase_bf16x32_icelake_(__m512i raw_bf16x32, int tiny, __m512 *absmax_f32x16,
                                                         __m512 *sumsq_first_f32x16, __m512 *sumsq_second_f32x16) {
    __m512 const first_f32x16 = nk_maxsim_rebase_bf16x16_icelake_(_mm512_castsi512_si256(raw_bf16x32), tiny);
    __m512 const second_f32x16 = nk_maxsim_rebase_bf16x16_icelake_(_mm512_extracti64x4_epi64(raw_bf16x32, 1), tiny);
    nk_maxsim_measure_f32x16x2_icelake_(first_f32x16, second_f32x16, absmax_f32x16, sumsq_first_f32x16,
                                        sumsq_second_f32x16);
    return _mm512_inserti64x4(_mm512_castsi256_si512(nk_f32x16_to_bf16x16_skylake_(first_f32x16)),
                              nk_f32x16_to_bf16x16_skylake_(second_f32x16), 1);
}

/** Packs one BF16 vector into @p original and @p quantized, filling @p metadata. */
NUMKONG_INLINE void nk_maxsim_pack_vector_bf16_icelake_(nk_bf16_t const *source, nk_size_t depth, nk_bf16_t *original,
                                                        nk_i8_t *quantized, nk_size_t quantized_block_stride,
                                                        nk_maxsim_vector_metadata_f32_t *metadata) {
    __m512 absmax_f32x16 = _mm512_setzero_ps();
    __m512 sumsq_first_f32x16 = _mm512_setzero_ps(), sumsq_second_f32x16 = _mm512_setzero_ps();
    for (nk_size_t index = 0; index < depth; index += 32) {
        nk_size_t const chunk = depth - index < 32 ? depth - index : 32;
        nk_b512_vec_t source_bf16_vec;
        nk_partial_load_b16x32_skylake_(source + index, &source_bf16_vec, chunk);
        nk_partial_store_b16x32_skylake_(&source_bf16_vec, original + index, chunk);
        nk_maxsim_measure_f32x16x2_icelake_(nk_bf16x16_to_f32x16_skylake_(source_bf16_vec.ymms[0]),
                                            nk_bf16x16_to_f32x16_skylake_(source_bf16_vec.ymms[1]), &absmax_f32x16,
                                            &sumsq_first_f32x16, &sumsq_second_f32x16);
    }
    nk_f32_t norm_squared = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(sumsq_first_f32x16, sumsq_second_f32x16));
    nk_f32_t absmax = nk_reduce_max_f32x16_skylake_(absmax_f32x16);
    if (!nk_reduce_moments_in_range_bf16_serial_(norm_squared, depth)) {
        int const tiny = norm_squared < 0x1p-100f;
        absmax_f32x16 = sumsq_first_f32x16 = sumsq_second_f32x16 = _mm512_setzero_ps();
        for (nk_size_t index = 0; index < depth; index += 32) {
            nk_bf16_t *row = original + index;
            __m512i const rebased_bf16x32 = nk_maxsim_rebase_bf16x32_icelake_(
                _mm512_loadu_si512(row), tiny, &absmax_f32x16, &sumsq_first_f32x16, &sumsq_second_f32x16);
            _mm512_storeu_si512(row, rebased_bf16x32);
        }
        norm_squared = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(sumsq_first_f32x16, sumsq_second_f32x16));
        absmax = nk_reduce_max_f32x16_skylake_(absmax_f32x16);
    }
    nk_f32_t const scale = nk_maxsim_scale_f32_serial_(absmax, 127.0f);

    // Original rows span multiples of 32 values, zero past the depth, so whole loads stay inside
    __m512 const scale_f32x16 = _mm512_set1_ps(scale);
    __m256i const ones_u8x32 = _mm256_set1_epi8(1);
    __m256i sum_i32x8 = _mm256_setzero_si256();
    for (nk_size_t index = 0; index < depth; index += 32) {
        __m512i const original_bf16x32 = _mm512_loadu_si512(original + index);
        __m128i const low_i8x16 = _mm512_cvtepi32_epi8(nk_maxsim_quantize_f32x16_icelake_(
            nk_bf16x16_to_f32x16_skylake_(_mm512_castsi512_si256(original_bf16x32)), scale_f32x16));
        __m128i const high_i8x16 = _mm512_cvtepi32_epi8(nk_maxsim_quantize_f32x16_icelake_(
            nk_bf16x16_to_f32x16_skylake_(_mm512_extracti64x4_epi64(original_bf16x32, 1)), scale_f32x16));
        __m256i const codes_i8x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(low_i8x16), high_i8x16, 1);
        nk_size_t const codes = depth - index < 32 ? depth - index : 32;
        _mm256_mask_storeu_epi8(quantized + index / 64 * quantized_block_stride + index % 64,
                                (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)codes), codes_i8x32);
        sum_i32x8 = _mm256_dpbusd_epi32(sum_i32x8, ones_u8x32, codes_i8x32);
    }
    nk_maxsim_vector_metadata_f32_serial_(scale, norm_squared, nk_reduce_add_i32x8_haswell_(sum_i32x8), metadata);
}

/** Packs one F16 vector into @p original and @p quantized, filling @p metadata. */
NUMKONG_INLINE void nk_maxsim_pack_vector_f16_icelake_(nk_f16_t const *source, nk_size_t depth, nk_f16_t *original,
                                                       nk_i8_t *quantized, nk_size_t quantized_block_stride,
                                                       nk_maxsim_vector_metadata_f32_t *metadata) {
    __m512 absmax_f32x16 = _mm512_setzero_ps();
    __m512 sumsq_first_f32x16 = _mm512_setzero_ps(), sumsq_second_f32x16 = _mm512_setzero_ps();
    for (nk_size_t index = 0; index < depth; index += 32) {
        nk_size_t const chunk = depth - index < 32 ? depth - index : 32;
        nk_b512_vec_t source_f16_vec;
        nk_partial_load_b16x32_skylake_(source + index, &source_f16_vec, chunk);
        nk_partial_store_b16x32_skylake_(&source_f16_vec, original + index, chunk);
        nk_maxsim_measure_f32x16x2_icelake_(_mm512_cvtph_ps(source_f16_vec.ymms[0]),
                                            _mm512_cvtph_ps(source_f16_vec.ymms[1]), &absmax_f32x16,
                                            &sumsq_first_f32x16, &sumsq_second_f32x16);
    }
    nk_f32_t const norm_squared = nk_reduce_add_f32x16_skylake_(_mm512_add_ps(sumsq_first_f32x16, sumsq_second_f32x16));
    nk_f32_t const scale = nk_maxsim_scale_f32_serial_(nk_reduce_max_f32x16_skylake_(absmax_f32x16), 127.0f);

    // Original rows span multiples of 32 values, zero past the depth, so whole loads stay inside
    __m512 const scale_f32x16 = _mm512_set1_ps(scale);
    __m256i const ones_u8x32 = _mm256_set1_epi8(1);
    __m256i sum_i32x8 = _mm256_setzero_si256();
    for (nk_size_t index = 0; index < depth; index += 32) {
        __m512i const original_f16x32 = _mm512_loadu_si512(original + index);
        __m128i const low_i8x16 = _mm512_cvtepi32_epi8(
            nk_maxsim_quantize_f32x16_icelake_(_mm512_cvtph_ps(_mm512_castsi512_si256(original_f16x32)), scale_f32x16));
        __m128i const high_i8x16 = _mm512_cvtepi32_epi8(nk_maxsim_quantize_f32x16_icelake_(
            _mm512_cvtph_ps(_mm512_extracti64x4_epi64(original_f16x32, 1)), scale_f32x16));
        __m256i const codes_i8x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(low_i8x16), high_i8x16, 1);
        nk_size_t const codes = depth - index < 32 ? depth - index : 32;
        _mm256_mask_storeu_epi8(quantized + index / 64 * quantized_block_stride + index % 64,
                                (__mmask32)_bzhi_u32(0xFFFFFFFF, (unsigned int)codes), codes_i8x32);
        sum_i32x8 = _mm256_dpbusd_epi32(sum_i32x8, ones_u8x32, codes_i8x32);
    }
    nk_maxsim_vector_metadata_f32_serial_(scale, norm_squared, nk_reduce_add_i32x8_haswell_(sum_i32x8), metadata);
}

/** Packs one F32 vector into @p original and @p quantized, filling @p metadata. */
NUMKONG_INLINE void nk_maxsim_pack_vector_f32_icelake_(nk_f32_t const *source, nk_size_t depth, nk_f32_t *original,
                                                       nk_i8_t *quantized, nk_size_t quantized_block_stride,
                                                       nk_maxsim_vector_metadata_f64_t *metadata) {
    __m512 absmax_f32x16 = _mm512_setzero_ps();
    __m512d sumsq_low_f64x8 = _mm512_setzero_pd(), sumsq_high_f64x8 = _mm512_setzero_pd();
    for (nk_size_t index = 0; index < depth; index += 16) {
        nk_size_t const chunk = depth - index < 16 ? depth - index : 16;
        nk_b512_vec_t source_f32_vec;
        nk_partial_load_b32x16_skylake_(source + index, &source_f32_vec, chunk);
        nk_partial_store_b32x16_skylake_(&source_f32_vec, original + index, chunk);
        nk_maxsim_measure_f32x16_icelake_(source_f32_vec.zmm_ps, &absmax_f32x16, &sumsq_low_f64x8, &sumsq_high_f64x8);
    }
    nk_f64_t const norm_squared = nk_reduce_add_f64x8_skylake_(_mm512_add_pd(sumsq_low_f64x8, sumsq_high_f64x8));
    nk_f32_t const scale = nk_maxsim_scale_f32_serial_(nk_reduce_max_f32x16_skylake_(absmax_f32x16), 127.0f);

    // Original rows span multiples of 16 values, zero past the depth, so whole loads stay inside
    __m512 const scale_f32x16 = _mm512_set1_ps(scale);
    __m128i const ones_u8x16 = _mm_set1_epi8(1);
    __m128i sum_i32x4 = _mm_setzero_si128();
    for (nk_size_t index = 0; index < depth; index += 16) {
        __m128i const codes_i8x16 = _mm512_cvtepi32_epi8(
            nk_maxsim_quantize_f32x16_icelake_(_mm512_loadu_ps(original + index), scale_f32x16));
        nk_size_t const codes = depth - index < 16 ? depth - index : 16;
        _mm_mask_storeu_epi8(quantized + index / 64 * quantized_block_stride + index % 64,
                             (__mmask16)_bzhi_u32(0xFFFF, (unsigned int)codes), codes_i8x16);
        sum_i32x4 = _mm_dpbusd_epi32(sum_i32x4, ones_u8x16, codes_i8x16);
    }
    sum_i32x4 = _mm_add_epi32(sum_i32x4, _mm_shuffle_epi32(sum_i32x4, _MM_SHUFFLE(1, 0, 3, 2)));
    sum_i32x4 = _mm_add_epi32(sum_i32x4, _mm_shuffle_epi32(sum_i32x4, _MM_SHUFFLE(2, 3, 0, 1)));
    nk_maxsim_vector_metadata_f64_serial_(scale, norm_squared, _mm_cvtsi128_si32(sum_i32x4), metadata);
}

#pragma endregion Packing

#if NUMKONG_TARGET_ICELAKE

#pragma region F32 Floats

#if NUMKONG_FAMILY_MAXSIM
NUMKONG_API nk_status_t nk_maxsim_pack_size_f32_icelake(nk_size_t vector_count, nk_size_t depth,
                                                        nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F32) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);
    bytes = nk_maxsim_pack_size_serial_(vector_count, depth, sizeof(nk_f32_t), 64);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_maxsim_packed_shape_f32_icelake(void const *packed, nk_size_t *vectors, nk_size_t *depth,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_maxsim_packed_shape_(packed, vectors, depth);
}

NUMKONG_API nk_status_t nk_maxsim_pack_f32_icelake( //
    nk_f32_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, void *packed,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_size_t const element_bytes = sizeof(nk_f32_t);
    nk_size_t depth_i8_padded = nk_maxsim_packed_header_setup_serial_(packed, vector_count, depth, 64, element_bytes,
                                                                      nk_cap_icelake_k);

    nk_maxsim_packed_header_t const *header = (nk_maxsim_packed_header_t const *)packed;
    nk_i8_t *quantized_i8 = (nk_i8_t *)nk_advance_bytes_(packed, header->offset_i8_data);
    nk_maxsim_vector_metadata_f64_t *metadata = (nk_maxsim_vector_metadata_f64_t *)nk_advance_bytes_(
        packed, header->offset_metadata);
    char *originals = (char *)packed + header->offset_original_data;
    nk_size_t const original_stride = header->original_stride;

    for (nk_size_t vector_index = 0; vector_index < vector_count; vector_index++)
        nk_maxsim_pack_vector_f32_icelake_((nk_f32_t const *)nk_advance_bytes_const_(vectors, vector_index * stride),
                                           depth, (nk_f32_t *)(originals + vector_index * original_stride),
                                           quantized_i8 + vector_index * depth_i8_padded, 64, metadata + vector_index);

    return nk_success_k;
}

#pragma endregion F32 Floats

#pragma region F16 Floats

NUMKONG_API nk_status_t nk_maxsim_pack_size_f16_icelake(nk_size_t vector_count, nk_size_t depth,
                                                        nk_workspace_t *workspace) {
    nk_size_t bytes = 0;
    if (!NUMKONG_DTYPE_F16) return nk_workspace_fill_pack_(workspace, &bytes, nk_unsupported_k);

    bytes = nk_maxsim_pack_size_serial_(vector_count, depth, sizeof(nk_f16_t), 64);
    return nk_workspace_fill_pack_(workspace, &bytes, nk_success_k);
}

NUMKONG_API nk_status_t nk_maxsim_packed_shape_f16_icelake(void const *packed, nk_size_t *vectors, nk_size_t *depth,
                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    return nk_maxsim_packed_shape_(packed, vectors, depth);
}

NUMKONG_API nk_status_t nk_maxsim_pack_f16_icelake( //
    nk_f16_t const *vectors, nk_size_t vector_count, nk_size_t depth, nk_size_t stride, void *packed,
    nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    nk_size_t const element_bytes = sizeof(nk_f16_t);
    nk_size_t depth_i8_padded = nk_maxsim_packed_header_setup_serial_(packed, vector_count, depth, 64, element_bytes,
                                                                      nk_cap_icelake_k);

    nk_maxsim_packed_header_t const *header = (nk_maxsim_packed_header_t const *)packed;
    nk_i8_t *quantized_i8 = (nk_i8_t *)nk_advance_bytes_(packed, header->offset_i8_data);
    nk_maxsim_vector_metadata_f32_t *metadata = (nk_maxsim_vector_metadata_f32_t *)nk_advance_bytes_(
        packed, header->offset_metadata);
    char *originals = (char *)packed + header->offset_original_data;
    nk_size_t const original_stride = header->original_stride;

    for (nk_size_t vector_index = 0; vector_index < vector_count; vector_index++)
        nk_maxsim_pack_vector_f16_icelake_((nk_f16_t const *)nk_advance_bytes_const_(vectors, vector_index * stride),
                                           depth, (nk_f16_t *)(originals + vector_index * original_stride),
                                           quantized_i8 + vector_index * depth_i8_padded, 64, metadata + vector_index);

    return nk_success_k;
}

#pragma endregion F16 Floats

#pragma region Compute Functions

/** Refines the screened @p candidates of one query, numbered from @p document_start , against
 *  their F32 originals and raises @p best_cosine to the best of them. */
NUMKONG_INLINE void nk_maxsim_refine_candidates_f32_icelake_(nk_maxsim_packed_regions_f64_t const *regions,
                                                             nk_size_t query_index, nk_size_t document_start,
                                                             nk_u32_t const *candidates, nk_size_t candidate_count,
                                                             nk_size_t depth, nk_f64_t *best_cosine) {
    for (nk_size_t candidate_index = 0; candidate_index < candidate_count; candidate_index++) {
        nk_size_t const document_index = document_start + candidates[candidate_index];
        nk_f64_t const dot = nk_maxsim_refine_f32_icelake_(
            regions->query_originals + query_index * regions->query_original_stride,
            regions->document_originals + document_index * regions->document_original_stride, depth);
        nk_maxsim_best_cosine_update_f64_serial_(dot, regions->query_metadata[query_index].inverse_norm,
                                                 regions->document_metadata[document_index].inverse_norm, best_cosine);
    }
}

NUMKONG_API nk_status_t nk_maxsim_packed_f32_icelake( //
    void const *query_packed, void const *document_packed, nk_f64_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t query_count, document_count, depth;
    nk_status_t const packed_status = nk_maxsim_packed_validate_(query_packed, document_packed, nk_cap_icelake_k,
                                                                 &query_count, &document_count, &depth);
    if (packed_status != nk_success_k) return packed_status;

    nk_maxsim_packed_regions_f64_t regions = nk_maxsim_extract_packed_regions_f64_serial_(query_packed,
                                                                                          document_packed);
    nk_f64_t const poison = nk_maxsim_packed_poison_f64_serial_(&regions, query_count, document_count);
    if (poison != 0) {
        *result = poison;
        return nk_success_k;
    }
    nk_size_t const metadata_stride = sizeof(nk_maxsim_vector_metadata_f64_t) / sizeof(nk_f32_t);
    nk_f32_t const residue = 0.5f * nk_sqrt_f32_serial_((nk_f32_t)depth);
    nk_i32_t dots[32 * 128];
    nk_u32_t candidates[128];
    nk_f64_t total_angular_distance = 0.0, total_compensation = 0.0;

    for (nk_size_t query_start = 0; query_start < query_count; query_start += 32) {
        nk_size_t const query_tile = query_count - query_start < 32 ? query_count - query_start : 32;
        nk_maxsim_screen_error_t errors[32];
        nk_f32_t lower_bounds[32];
        nk_f64_t best_cosines[32];
        nk_maxsim_query_tile_begin_f64_serial_(&regions, query_start, query_tile, residue, depth, errors, lower_bounds,
                                               best_cosines);

        for (nk_size_t document_start = 0; document_start < document_count; document_start += 128) {
            nk_size_t const document_tile = document_count - document_start < 128 ? document_count - document_start
                                                                                  : 128;
            nk_maxsim_coarse_dots_icelake_(regions.query_quantized + query_start * regions.depth_i8_padded,
                                           regions.document_quantized + document_start * regions.depth_i8_padded,
                                           &regions.document_metadata[document_start].sum_i8_i32, metadata_stride,
                                           query_tile, document_tile, regions.depth_i8_padded, dots);
            nk_f32_t const *weights = &regions.document_metadata[document_start].screen_weight_f32;

            for (nk_size_t query_index = 0; query_index < query_tile; query_index++) {
                nk_size_t const query_global_index = query_start + query_index;
                nk_maxsim_screen_floor_f64_serial_(best_cosines[query_index],
                                                   regions.query_metadata[query_global_index].screen_weight_f32, depth,
                                                   &lower_bounds[query_index]);
                nk_size_t const candidate_count = nk_maxsim_screen_query_serial_(
                    dots + query_index * document_tile, weights, metadata_stride, document_tile, errors[query_index],
                    &lower_bounds[query_index], candidates);
                nk_maxsim_refine_candidates_f32_icelake_(&regions, query_global_index, document_start, candidates,
                                                         candidate_count, depth, &best_cosines[query_index]);
            }
        }

        nk_maxsim_angular_accumulate_f64_serial_(best_cosines, query_tile, &total_angular_distance,
                                                 &total_compensation);
    }
    *result = (total_angular_distance + total_compensation);

    return nk_success_k;
}

/** Refines the screened @p candidates of one query, numbered from @p document_start , against
 *  their F16 originals and raises @p best_cosine to the best of them. */
NUMKONG_INLINE void nk_maxsim_refine_candidates_f16_icelake_(nk_maxsim_packed_regions_f32_t const *regions,
                                                             nk_size_t query_index, nk_size_t document_start,
                                                             nk_u32_t const *candidates, nk_size_t candidate_count,
                                                             nk_size_t depth, nk_f32_t *best_cosine) {
    for (nk_size_t candidate_index = 0; candidate_index < candidate_count; candidate_index++) {
        nk_size_t const document_index = document_start + candidates[candidate_index];
        nk_f32_t const dot = nk_maxsim_refine_f16_icelake_(
            regions->query_originals + query_index * regions->query_original_stride,
            regions->document_originals + document_index * regions->document_original_stride, depth);
        nk_maxsim_best_cosine_update_f32_serial_(dot, regions->query_metadata[query_index].inverse_norm,
                                                 regions->document_metadata[document_index].inverse_norm, best_cosine);
    }
}

NUMKONG_API nk_status_t nk_maxsim_packed_f16_icelake( //
    void const *query_packed, void const *document_packed, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;

    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t query_count, document_count, depth;
    nk_status_t const packed_status = nk_maxsim_packed_validate_(query_packed, document_packed, nk_cap_icelake_k,
                                                                 &query_count, &document_count, &depth);
    if (packed_status != nk_success_k) return packed_status;

    nk_maxsim_packed_regions_f32_t regions = nk_maxsim_extract_packed_regions_f32_serial_(query_packed,
                                                                                          document_packed);
    nk_f32_t const poison = nk_maxsim_packed_poison_f32_serial_(&regions, query_count, document_count);
    if (poison != 0) {
        *result = poison;
        return nk_success_k;
    }
    nk_size_t const metadata_stride = sizeof(nk_maxsim_vector_metadata_f32_t) / sizeof(nk_f32_t);
    nk_f32_t const residue = 0.5f * nk_sqrt_f32_serial_((nk_f32_t)depth);
    nk_i32_t dots[32 * 128];
    nk_u32_t candidates[128];
    nk_f32_t total_angular_distance = 0.0f;

    for (nk_size_t query_start = 0; query_start < query_count; query_start += 32) {
        nk_size_t const query_tile = query_count - query_start < 32 ? query_count - query_start : 32;
        nk_maxsim_screen_error_t errors[32];
        nk_f32_t lower_bounds[32];
        nk_f32_t best_cosines[32];
        nk_maxsim_query_tile_begin_f32_serial_(&regions, query_start, query_tile, residue, depth, errors, lower_bounds,
                                               best_cosines);

        for (nk_size_t document_start = 0; document_start < document_count; document_start += 128) {
            nk_size_t const document_tile = document_count - document_start < 128 ? document_count - document_start
                                                                                  : 128;
            nk_maxsim_coarse_dots_icelake_(regions.query_quantized + query_start * regions.depth_i8_padded,
                                           regions.document_quantized + document_start * regions.depth_i8_padded,
                                           &regions.document_metadata[document_start].sum_i8_i32, metadata_stride,
                                           query_tile, document_tile, regions.depth_i8_padded, dots);
            nk_f32_t const *weights = &regions.document_metadata[document_start].screen_weight_f32;

            for (nk_size_t query_index = 0; query_index < query_tile; query_index++) {
                nk_size_t const query_global_index = query_start + query_index;
                nk_maxsim_screen_floor_f32_serial_(best_cosines[query_index],
                                                   regions.query_metadata[query_global_index].screen_weight_f32, depth,
                                                   &lower_bounds[query_index]);
                nk_size_t const candidate_count = nk_maxsim_screen_query_serial_(
                    dots + query_index * document_tile, weights, metadata_stride, document_tile, errors[query_index],
                    &lower_bounds[query_index], candidates);
                nk_maxsim_refine_candidates_f16_icelake_(&regions, query_global_index, document_start, candidates,
                                                         candidate_count, depth, &best_cosines[query_index]);
            }
        }

        nk_maxsim_angular_accumulate_f32_serial_(best_cosines, query_tile, &total_angular_distance);
    }
    *result = total_angular_distance;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_MAXSIM

#pragma endregion Compute Functions

#endif // NUMKONG_TARGET_ICELAKE

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_ICELAKE_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_MAXSIM_ICELAKE_H
