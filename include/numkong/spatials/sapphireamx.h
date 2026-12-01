/**
 *  @file include/numkong/spatials/sapphireamx.h
 *  @author Ash Vardanian
 *  @date February 23, 2026
 *  @brief Batched spatial distances for Sapphire Rapids, AMX, with AVX-512 finalization.
 *
 *  @sa c/numkong/spatials.h
 */
#ifndef NUMKONG_SPATIALS_SAPPHIREAMX_H
#define NUMKONG_SPATIALS_SAPPHIREAMX_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_SAPPHIREAMX_

#include "numkong/spatial/skylake.h"
#include "numkong/spatial/serial.h"
#include "numkong/dots/serial.h"
#include "numkong/dots/sapphireamx.h"

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(                                                                                            \
    __attribute__((target(                                                                                               \
        "avx2,avx512f,avx512vl,avx512bw,avx512dq,avx512fp16,avx512vbmi,f16c,fma,bmi,bmi2,amx-tile,amx-bf16,amx-int8"))), \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "avx512f", "avx512vl", "avx512bw", "avx512dq", "avx512fp16", "avx512vbmi", "f16c", "fma", \
                   "bmi", "bmi2", "amx-tile", "amx-bf16", "amx-int8")
#endif

#pragma region Row Finalize Helpers

/** Angular distances of 16 pairs from dots and target sums of squares, with the serial rules. */
NUMKONG_INLINE __m512 nk_angular_f32x16_from_dot_sapphireamx_(__m512 dots_f32x16, __m512 query_norm_sq_f32x16,
                                                              __m512 query_rsqrt_f32x16,
                                                              __m512 target_norms_sq_f32x16) {
    __m512 zero_f32x16 = _mm512_setzero_ps();
    __m512 target_rsqrt_f32x16 = nk_rsqrt_f32x16_skylake_(target_norms_sq_f32x16);
    __m512 rsqrt_f32x16 = _mm512_mul_ps(query_rsqrt_f32x16, target_rsqrt_f32x16);
    __m512 normalized_f32x16 = _mm512_mul_ps(dots_f32x16, rsqrt_f32x16);
    __m512 angular_f32x16 = _mm512_sub_ps(_mm512_set1_ps(1.0f), normalized_f32x16);
    __mmask16 query_zero_m16 = _mm512_cmp_ps_mask(query_norm_sq_f32x16, zero_f32x16, _CMP_EQ_OQ);
    __mmask16 target_zero_m16 = _mm512_cmp_ps_mask(target_norms_sq_f32x16, zero_f32x16, _CMP_EQ_OQ);
    __mmask16 one_m16 = query_zero_m16 | target_zero_m16 | _mm512_cmp_ps_mask(dots_f32x16, zero_f32x16, _CMP_EQ_OQ);
    angular_f32x16 = _mm512_mask_mov_ps(angular_f32x16, one_m16, _mm512_set1_ps(1.0f));
    angular_f32x16 = _mm512_mask_mov_ps(angular_f32x16, query_zero_m16 & target_zero_m16, zero_f32x16);
    angular_f32x16 = _mm512_mask_mov_ps(angular_f32x16, _mm512_cmp_ps_mask(dots_f32x16, dots_f32x16, _CMP_UNORD_Q),
                                        dots_f32x16);
    // `max` returns its second operand for a NaN, which keeps the NaN
    return _mm512_max_ps(zero_f32x16, angular_f32x16);
}

/** Euclidean distances of 16 pairs from dots and sums of squares, keeping a NaN dot. */
NUMKONG_INLINE __m512 nk_euclidean_f32x16_from_dot_sapphireamx_(__m512 dots_f32x16, __m512 query_norm_sq_f32x16,
                                                                __m512 target_norms_sq_f32x16) {
    __m512 sum_norms_f32x16 = _mm512_add_ps(query_norm_sq_f32x16, target_norms_sq_f32x16);
    __m512 dist_sq_f32x16 = _mm512_fnmadd_ps(_mm512_set1_ps(2.0f), dots_f32x16, sum_norms_f32x16);
    return _mm512_sqrt_ps(_mm512_max_ps(_mm512_setzero_ps(), dist_sq_f32x16));
}

/** Angular from 16 i32 dots: ab − d² is exact in u64 lanes, which AVX-512DQ rounds once. */
NUMKONG_INLINE __m512 nk_angular_i32x16_from_dot_sapphireamx_(__m512i dots_i32x16, __m512i query_norm_sq_u32x16,
                                                              __m512i target_norms_sq_u32x16) {
    // Multiplies read the even 32-bit lanes, so the odd ones shift down and interleave back after
    __m512i const interleave_i32x16 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    __m512i const odd_dots_i32x16 = _mm512_srli_epi64(dots_i32x16, 32);
    __m512i const even_products_u64x8 = _mm512_mul_epu32(query_norm_sq_u32x16, target_norms_sq_u32x16);
    __m512i const odd_products_u64x8 = _mm512_mul_epu32(query_norm_sq_u32x16,
                                                        _mm512_srli_epi64(target_norms_sq_u32x16, 32));
    __m512i const even_gaps_u64x8 = _mm512_sub_epi64(even_products_u64x8, _mm512_mul_epi32(dots_i32x16, dots_i32x16));
    __m512i const odd_gaps_u64x8 = _mm512_sub_epi64(odd_products_u64x8,
                                                    _mm512_mul_epi32(odd_dots_i32x16, odd_dots_i32x16));
    __m512 const products_f32x16 = _mm512_permutex2var_ps(
        _mm512_castps256_ps512(_mm512_cvtepu64_ps(even_products_u64x8)), interleave_i32x16,
        _mm512_castps256_ps512(_mm512_cvtepu64_ps(odd_products_u64x8)));
    __m512 const gaps_f32x16 = _mm512_permutex2var_ps(_mm512_castps256_ps512(_mm512_cvtepu64_ps(even_gaps_u64x8)),
                                                      interleave_i32x16,
                                                      _mm512_castps256_ps512(_mm512_cvtepu64_ps(odd_gaps_u64x8)));
    __m512 const dots_f32x16 = _mm512_cvtepi32_ps(dots_i32x16), norms_f32x16 = _mm512_sqrt_ps(products_f32x16);
    // A positive d gives (ab − d²) / (ab + d · s), the rest (s − d) / s, neither cancelling
    __mmask16 const positive_m16 = _mm512_cmpgt_epi32_mask(dots_i32x16, _mm512_setzero_si512());
    __m512 const numerators_f32x16 = _mm512_mask_mov_ps(_mm512_sub_ps(norms_f32x16, dots_f32x16), positive_m16,
                                                        gaps_f32x16);
    __m512 const denominators_f32x16 = _mm512_mask_fmadd_ps(norms_f32x16, positive_m16, dots_f32x16, products_f32x16);
    __m512 const angular_f32x16 = _mm512_div_ps(numerators_f32x16, denominators_f32x16);
    __mmask16 const query_zero_m16 = _mm512_testn_epi32_mask(query_norm_sq_u32x16, query_norm_sq_u32x16);
    __mmask16 const target_zero_m16 = _mm512_testn_epi32_mask(target_norms_sq_u32x16, target_norms_sq_u32x16);
    __mmask16 const unit_m16 = query_zero_m16 | target_zero_m16 | _mm512_testn_epi32_mask(dots_i32x16, dots_i32x16);
    return _mm512_maskz_mov_ps((__mmask16) ~(query_zero_m16 & target_zero_m16),
                               _mm512_mask_mov_ps(angular_f32x16, unit_m16, _mm512_set1_ps(1.0f)));
}

/** Angular from 16 u32 dots: ab − d² is exact in u64 lanes, which AVX-512DQ rounds once. */
NUMKONG_INLINE __m512 nk_angular_u32x16_from_dot_sapphireamx_(__m512i dots_u32x16, __m512i query_norm_sq_u32x16,
                                                              __m512i target_norms_sq_u32x16) {
    // Multiplies read the even 32-bit lanes, so the odd ones shift down and interleave back after
    __m512i const interleave_i32x16 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    __m512i const odd_dots_u32x16 = _mm512_srli_epi64(dots_u32x16, 32);
    __m512i const even_products_u64x8 = _mm512_mul_epu32(query_norm_sq_u32x16, target_norms_sq_u32x16);
    __m512i const odd_products_u64x8 = _mm512_mul_epu32(query_norm_sq_u32x16,
                                                        _mm512_srli_epi64(target_norms_sq_u32x16, 32));
    __m512i const even_gaps_u64x8 = _mm512_sub_epi64(even_products_u64x8, _mm512_mul_epu32(dots_u32x16, dots_u32x16));
    __m512i const odd_gaps_u64x8 = _mm512_sub_epi64(odd_products_u64x8,
                                                    _mm512_mul_epu32(odd_dots_u32x16, odd_dots_u32x16));
    __m512 const products_f32x16 = _mm512_permutex2var_ps(
        _mm512_castps256_ps512(_mm512_cvtepu64_ps(even_products_u64x8)), interleave_i32x16,
        _mm512_castps256_ps512(_mm512_cvtepu64_ps(odd_products_u64x8)));
    __m512 const gaps_f32x16 = _mm512_permutex2var_ps(_mm512_castps256_ps512(_mm512_cvtepu64_ps(even_gaps_u64x8)),
                                                      interleave_i32x16,
                                                      _mm512_castps256_ps512(_mm512_cvtepu64_ps(odd_gaps_u64x8)));
    __m512 const dots_f32x16 = _mm512_cvtepu32_ps(dots_u32x16), norms_f32x16 = _mm512_sqrt_ps(products_f32x16);
    // (ab − d²) / (ab + d · s) never cancels for a non-negative d, and the rules cover d = 0
    __m512 const angular_f32x16 = _mm512_div_ps(gaps_f32x16,
                                                _mm512_fmadd_ps(dots_f32x16, norms_f32x16, products_f32x16));
    __mmask16 const query_zero_m16 = _mm512_testn_epi32_mask(query_norm_sq_u32x16, query_norm_sq_u32x16);
    __mmask16 const target_zero_m16 = _mm512_testn_epi32_mask(target_norms_sq_u32x16, target_norms_sq_u32x16);
    __mmask16 const unit_m16 = query_zero_m16 | target_zero_m16 | _mm512_testn_epi32_mask(dots_u32x16, dots_u32x16);
    return _mm512_maskz_mov_ps((__mmask16) ~(query_zero_m16 & target_zero_m16),
                               _mm512_mask_mov_ps(angular_f32x16, unit_m16, _mm512_set1_ps(1.0f)));
}

/** Euclidean from 16 i32 dots: a + b − 2d is exact in i64 lanes, which AVX-512DQ rounds once. */
NUMKONG_INLINE __m512 nk_euclidean_i32x16_from_dot_sapphireamx_(__m512i dots_i32x16, __m512i query_norm_sq_u64x8,
                                                                __m512i target_norms_sq_u32x16) {
    // Shifts split the even and odd 32-bit lanes into 64-bit ones, doubling the dots on the way
    __m512i const interleave_i32x16 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    __m512i const even_doubled_dots_i64x8 = _mm512_srai_epi64(_mm512_slli_epi64(dots_i32x16, 32), 31);
    __m512i const odd_doubled_dots_i64x8 = _mm512_srai_epi64(_mm512_maskz_mov_epi32(0xAAAA, dots_i32x16), 31);
    __m512i const even_sums_u64x8 = _mm512_add_epi64(query_norm_sq_u64x8,
                                                     _mm512_maskz_mov_epi32(0x5555, target_norms_sq_u32x16));
    __m512i const odd_sums_u64x8 = _mm512_add_epi64(query_norm_sq_u64x8, _mm512_srli_epi64(target_norms_sq_u32x16, 32));
    __m512i const even_dist_sq_i64x8 = _mm512_sub_epi64(even_sums_u64x8, even_doubled_dots_i64x8);
    __m512i const odd_dist_sq_i64x8 = _mm512_sub_epi64(odd_sums_u64x8, odd_doubled_dots_i64x8);
    __m512 const dist_sq_f32x16 = _mm512_permutex2var_ps(_mm512_castps256_ps512(_mm512_cvtepi64_ps(even_dist_sq_i64x8)),
                                                         interleave_i32x16,
                                                         _mm512_castps256_ps512(_mm512_cvtepi64_ps(odd_dist_sq_i64x8)));
    return _mm512_sqrt_ps(_mm512_max_ps(_mm512_setzero_ps(), dist_sq_f32x16));
}

/** Euclidean from 16 u32 dots: a + b − 2d is exact in i64 lanes, which AVX-512DQ rounds once. */
NUMKONG_INLINE __m512 nk_euclidean_u32x16_from_dot_sapphireamx_(__m512i dots_u32x16, __m512i query_norm_sq_u64x8,
                                                                __m512i target_norms_sq_u32x16) {
    // Shifts split the even and odd 32-bit lanes into 64-bit ones, doubling the dots on the way
    __m512i const interleave_i32x16 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    __m512i const even_doubled_dots_u64x8 = _mm512_srli_epi64(_mm512_slli_epi64(dots_u32x16, 32), 31);
    __m512i const odd_doubled_dots_u64x8 = _mm512_srli_epi64(_mm512_maskz_mov_epi32(0xAAAA, dots_u32x16), 31);
    __m512i const even_sums_u64x8 = _mm512_add_epi64(query_norm_sq_u64x8,
                                                     _mm512_maskz_mov_epi32(0x5555, target_norms_sq_u32x16));
    __m512i const odd_sums_u64x8 = _mm512_add_epi64(query_norm_sq_u64x8, _mm512_srli_epi64(target_norms_sq_u32x16, 32));
    __m512i const even_dist_sq_i64x8 = _mm512_sub_epi64(even_sums_u64x8, even_doubled_dots_u64x8);
    __m512i const odd_dist_sq_i64x8 = _mm512_sub_epi64(odd_sums_u64x8, odd_doubled_dots_u64x8);
    __m512 const dist_sq_f32x16 = _mm512_permutex2var_ps(_mm512_castps256_ps512(_mm512_cvtepi64_ps(even_dist_sq_i64x8)),
                                                         interleave_i32x16,
                                                         _mm512_castps256_ps512(_mm512_cvtepi64_ps(odd_dist_sq_i64x8)));
    return _mm512_sqrt_ps(_mm512_max_ps(_mm512_setzero_ps(), dist_sq_f32x16));
}

NUMKONG_INLINE void nk_angulars_row_f32dots_sapphireamx_(nk_f32_t *results, nk_f32_t const *norms,
                                                         nk_f32_t query_norm_sq, nk_size_t count) {
    __m512 query_norm_sq_f32x16 = _mm512_set1_ps(query_norm_sq);
    // Separate reciprocal square roots avoid overflowing the product of two finite-but-large norms.
    __m512 query_rsqrt_f32x16 = nk_rsqrt_f32x16_skylake_(query_norm_sq_f32x16);
    nk_size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 dots_f32x16 = _mm512_loadu_ps(results + i);
        __m512 norms_f32x16 = _mm512_loadu_ps(norms + i);
        _mm512_storeu_ps(results + i, nk_angular_f32x16_from_dot_sapphireamx_(dots_f32x16, query_norm_sq_f32x16,
                                                                              query_rsqrt_f32x16, norms_f32x16));
    }
    if (i < count) {
        __mmask16 tail_m16 = (__mmask16)((1u << (count - i)) - 1);
        __m512 dots_f32x16 = _mm512_maskz_loadu_ps(tail_m16, results + i);
        __m512 norms_f32x16 = _mm512_maskz_loadu_ps(tail_m16, norms + i);
        _mm512_mask_storeu_ps(results + i, tail_m16,
                              nk_angular_f32x16_from_dot_sapphireamx_(dots_f32x16, query_norm_sq_f32x16,
                                                                      query_rsqrt_f32x16, norms_f32x16));
    }
}

NUMKONG_INLINE void nk_euclideans_row_f32dots_sapphireamx_(nk_f32_t *results, nk_f32_t const *norms,
                                                           nk_f32_t query_norm_sq, nk_size_t count) {
    __m512 query_norm_sq_f32x16 = _mm512_set1_ps(query_norm_sq);
    nk_size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 dots_f32x16 = _mm512_loadu_ps(results + i);
        __m512 norms_f32x16 = _mm512_loadu_ps(norms + i);
        _mm512_storeu_ps(results + i,
                         nk_euclidean_f32x16_from_dot_sapphireamx_(dots_f32x16, query_norm_sq_f32x16, norms_f32x16));
    }
    if (i < count) {
        __mmask16 tail_m16 = (__mmask16)((1u << (count - i)) - 1);
        __m512 dots_f32x16 = _mm512_maskz_loadu_ps(tail_m16, results + i);
        __m512 norms_f32x16 = _mm512_maskz_loadu_ps(tail_m16, norms + i);
        _mm512_mask_storeu_ps(
            results + i, tail_m16,
            nk_euclidean_f32x16_from_dot_sapphireamx_(dots_f32x16, query_norm_sq_f32x16, norms_f32x16));
    }
}

NUMKONG_INLINE void nk_angulars_row_i32dots_sapphireamx_(nk_f32_t *results, nk_u32_t const *norms,
                                                         nk_u32_t query_norm_sq, nk_size_t count) {
    nk_i32_t *results_i32 = (nk_i32_t *)results;
    __m512i query_norm_sq_u32x16 = _mm512_set1_epi32((nk_i32_t)query_norm_sq);
    nk_size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512i dots_i32x16 = _mm512_loadu_si512((__m512i const *)(results_i32 + i));
        __m512i norms_u32x16 = _mm512_loadu_si512((__m512i const *)(norms + i));
        _mm512_storeu_ps(results + i,
                         nk_angular_i32x16_from_dot_sapphireamx_(dots_i32x16, query_norm_sq_u32x16, norms_u32x16));
    }
    if (i < count) {
        __mmask16 tail_m16 = (__mmask16)((1u << (count - i)) - 1);
        __m512i dots_i32x16 = _mm512_maskz_loadu_epi32(tail_m16, results_i32 + i);
        __m512i norms_u32x16 = _mm512_maskz_loadu_epi32(tail_m16, norms + i);
        _mm512_mask_storeu_ps(results + i, tail_m16,
                              nk_angular_i32x16_from_dot_sapphireamx_(dots_i32x16, query_norm_sq_u32x16, norms_u32x16));
    }
}

NUMKONG_INLINE void nk_euclideans_row_i32dots_sapphireamx_(nk_f32_t *results, nk_u32_t const *norms,
                                                           nk_u32_t query_norm_sq, nk_size_t count) {
    nk_i32_t *results_i32 = (nk_i32_t *)results;
    __m512i query_norm_sq_u64x8 = _mm512_set1_epi64((nk_i64_t)query_norm_sq);
    nk_size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512i dots_i32x16 = _mm512_loadu_si512((__m512i const *)(results_i32 + i));
        __m512i norms_u32x16 = _mm512_loadu_si512((__m512i const *)(norms + i));
        _mm512_storeu_ps(results + i,
                         nk_euclidean_i32x16_from_dot_sapphireamx_(dots_i32x16, query_norm_sq_u64x8, norms_u32x16));
    }
    if (i < count) {
        __mmask16 tail_m16 = (__mmask16)((1u << (count - i)) - 1);
        __m512i dots_i32x16 = _mm512_maskz_loadu_epi32(tail_m16, results_i32 + i);
        __m512i norms_u32x16 = _mm512_maskz_loadu_epi32(tail_m16, norms + i);
        _mm512_mask_storeu_ps(
            results + i, tail_m16,
            nk_euclidean_i32x16_from_dot_sapphireamx_(dots_i32x16, query_norm_sq_u64x8, norms_u32x16));
    }
}

NUMKONG_INLINE void nk_angulars_row_u32dots_sapphireamx_(nk_f32_t *results, nk_u32_t const *norms,
                                                         nk_u32_t query_norm_sq, nk_size_t count) {
    nk_u32_t *results_u32 = (nk_u32_t *)results;
    __m512i query_norm_sq_u32x16 = _mm512_set1_epi32((nk_i32_t)query_norm_sq);
    nk_size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512i dots_u32x16 = _mm512_loadu_si512((__m512i const *)(results_u32 + i));
        __m512i norms_u32x16 = _mm512_loadu_si512((__m512i const *)(norms + i));
        _mm512_storeu_ps(results + i,
                         nk_angular_u32x16_from_dot_sapphireamx_(dots_u32x16, query_norm_sq_u32x16, norms_u32x16));
    }
    if (i < count) {
        __mmask16 tail_m16 = (__mmask16)((1u << (count - i)) - 1);
        __m512i dots_u32x16 = _mm512_maskz_loadu_epi32(tail_m16, results_u32 + i);
        __m512i norms_u32x16 = _mm512_maskz_loadu_epi32(tail_m16, norms + i);
        _mm512_mask_storeu_ps(results + i, tail_m16,
                              nk_angular_u32x16_from_dot_sapphireamx_(dots_u32x16, query_norm_sq_u32x16, norms_u32x16));
    }
}

NUMKONG_INLINE void nk_euclideans_row_u32dots_sapphireamx_(nk_f32_t *results, nk_u32_t const *norms,
                                                           nk_u32_t query_norm_sq, nk_size_t count) {
    nk_u32_t *results_u32 = (nk_u32_t *)results;
    __m512i query_norm_sq_u64x8 = _mm512_set1_epi64((nk_i64_t)query_norm_sq);
    nk_size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512i dots_u32x16 = _mm512_loadu_si512((__m512i const *)(results_u32 + i));
        __m512i norms_u32x16 = _mm512_loadu_si512((__m512i const *)(norms + i));
        _mm512_storeu_ps(results + i,
                         nk_euclidean_u32x16_from_dot_sapphireamx_(dots_u32x16, query_norm_sq_u64x8, norms_u32x16));
    }
    if (i < count) {
        __mmask16 tail_m16 = (__mmask16)((1u << (count - i)) - 1);
        __m512i dots_u32x16 = _mm512_maskz_loadu_epi32(tail_m16, results_u32 + i);
        __m512i norms_u32x16 = _mm512_maskz_loadu_epi32(tail_m16, norms + i);
        _mm512_mask_storeu_ps(
            results + i, tail_m16,
            nk_euclidean_u32x16_from_dot_sapphireamx_(dots_u32x16, query_norm_sq_u64x8, norms_u32x16));
    }
}

#pragma endregion Row Finalize Helpers

#pragma region Through BF16

/** Turns the Gram dots of rows @p rows_begin to @p rows_end right of the diagonal and
 *  inside columns @p chunk_start to @p chunk_end into angulars, from their diagonal norms
 *  and @p column_norms_cache. */
NUMKONG_INLINE void nk_angulars_symmetric_chunk_f32dots_sapphireamx_(nk_f32_t *result, nk_size_t result_stride,
                                                                     nk_f32_t const *column_norms_cache,
                                                                     nk_size_t chunk_start, nk_size_t chunk_end,
                                                                     nk_size_t rows_begin, nk_size_t rows_end) {
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
        nk_size_t const column_start = chunk_start > row + 1 ? chunk_start : row + 1;
        if (column_start < chunk_end) {
            nk_f32_t row_norm;
            nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
            nk_angulars_row_f32dots_sapphireamx_(result_row + column_start,
                                                 column_norms_cache + column_start - chunk_start, row_norm,
                                                 chunk_end - column_start);
        }
    }
}

/** The euclidean twin of @c nk_angulars_symmetric_chunk_f32dots_sapphireamx_. */
NUMKONG_INLINE void nk_euclideans_symmetric_chunk_f32dots_sapphireamx_(nk_f32_t *result, nk_size_t result_stride,
                                                                       nk_f32_t const *column_norms_cache,
                                                                       nk_size_t chunk_start, nk_size_t chunk_end,
                                                                       nk_size_t rows_begin, nk_size_t rows_end) {
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
        nk_size_t const column_start = chunk_start > row + 1 ? chunk_start : row + 1;
        if (column_start < chunk_end) {
            nk_f32_t row_norm;
            nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
            nk_euclideans_row_f32dots_sapphireamx_(result_row + column_start,
                                                   column_norms_cache + column_start - chunk_start, row_norm,
                                                   chunk_end - column_start);
        }
    }
}

NUMKONG_INLINE void nk_symmetric_zero_diagonal_f32_sapphireamx_(nk_f32_t *result, nk_size_t result_stride,
                                                                nk_size_t rows_begin, nk_size_t rows_end) {
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

/** Finishes @p count relative sums at @p values into angulars, four at a time with masked tails;
 *  @p column_exponents and @p column_norms are readable four lanes past @p count. */
NUMKONG_INLINE void nk_angulars_scaled_finish_row_sapphireamx_(nk_f32_t *values, nk_size_t count, nk_f32_t mantissa,
                                                               nk_i32_t row_exponent, nk_i32_t const *column_exponents,
                                                               nk_f32_t row_norm, nk_f32_t const *column_norms) {
    for (nk_size_t column = 0; column < count; column += 4) {
        __mmask8 const column_m8 = count - column < 4 ? (__mmask8)((1u << (count - column)) - 1) : (__mmask8)0xF;
        nk_b128_vec_t values_vec;
        values_vec.xmm_ps = _mm_maskz_loadu_ps(column_m8, values + column);
        nk_angular_f32x4_from_relative_skylake_(&values_vec, mantissa, row_exponent, column_exponents + column,
                                                row_norm, column_norms + column);
        _mm_mask_storeu_ps(values + column, column_m8, values_vec.xmm_ps);
    }
}

/** The euclidean twin of @c nk_angulars_scaled_finish_row_sapphireamx_. */
NUMKONG_INLINE void nk_euclideans_scaled_finish_row_sapphireamx_(nk_f32_t *values, nk_size_t count, nk_f32_t mantissa,
                                                                 nk_i32_t row_exponent,
                                                                 nk_i32_t const *column_exponents, nk_f32_t row_norm,
                                                                 nk_f32_t const *column_norms) {
    for (nk_size_t column = 0; column < count; column += 4) {
        __mmask8 const column_m8 = count - column < 4 ? (__mmask8)((1u << (count - column)) - 1) : (__mmask8)0xF;
        nk_b128_vec_t values_vec;
        values_vec.xmm_ps = _mm_maskz_loadu_ps(column_m8, values + column);
        nk_euclidean_f32x4_from_relative_skylake_(&values_vec, mantissa, row_exponent, column_exponents + column,
                                                  row_norm, column_norms + column);
        _mm_mask_storeu_ps(values + column, column_m8, values_vec.xmm_ps);
    }
}

#pragma endregion Through BF16

#pragma region BF16 Packed

NUMKONG_INLINE void nk_angulars_packed_finalize_bf16_sapphireamx_(nk_bf16_t const *a, void const *b_packed, nk_f32_t *c,
                                                                  nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_size_t a_stride_elements, nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_f32_t const *b_norms = (nk_f32_t const *)((char const *)b_packed + header->norms_byte_offset);
    int const columns_in_range = nk_cross_all_in_range_bf16_serial_(b_norms, columns, depth);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t query_norm_sq = nk_dots_reduce_sumsq_bf16_skylake_(a + row * a_stride_elements, depth,
                                                                    sizeof(nk_bf16_t));
        nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_angulars_row_f32dots_sapphireamx_(result_row, b_norms, query_norm_sq, columns);
        int const row_in_range = columns_in_range &&
                                 nk_cross_norms_in_range_bf16_serial_(query_norm_sq, query_norm_sq, depth);
        for (nk_size_t column = 0; !row_in_range && column < columns; ++column) {
            nk_f32_t column_norm;
            nk_copy_bytes_(&column_norm, (nk_byte_t const *)b_norms + column * sizeof(column_norm),
                           sizeof(column_norm));
            if (nk_cross_norms_in_range_bf16_serial_(query_norm_sq, column_norm, depth)) continue;
            nk_f32_t const stored = nk_angular_rescaled_bf16_serial_(
                a + row * a_stride_elements, nk_cross_packed_column_bf16_sapphireamx_(b_packed, column), depth);
            nk_copy_bytes_((nk_byte_t *)result_row + column * sizeof(stored), &stored, sizeof(stored));
        }
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_bf16_sapphireamx_(nk_bf16_t const *a, void const *b_packed,
                                                                    nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                    nk_size_t depth, nk_size_t a_stride_elements,
                                                                    nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_f32_t const *b_norms = (nk_f32_t const *)((char const *)b_packed + header->norms_byte_offset);
    int const columns_in_range = nk_cross_all_in_range_bf16_serial_(b_norms, columns, depth);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t query_norm_sq = nk_dots_reduce_sumsq_bf16_skylake_(a + row * a_stride_elements, depth,
                                                                    sizeof(nk_bf16_t));
        nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_euclideans_row_f32dots_sapphireamx_(result_row, b_norms, query_norm_sq, columns);
        int const row_in_range = columns_in_range &&
                                 nk_cross_norms_in_range_bf16_serial_(query_norm_sq, query_norm_sq, depth);
        for (nk_size_t column = 0; !row_in_range && column < columns; ++column) {
            nk_f32_t column_norm;
            nk_copy_bytes_(&column_norm, (nk_byte_t const *)b_norms + column * sizeof(column_norm),
                           sizeof(column_norm));
            if (nk_cross_norms_in_range_bf16_serial_(query_norm_sq, column_norm, depth)) continue;
            nk_f32_t const stored = nk_euclidean_rescaled_bf16_serial_(
                a + row * a_stride_elements, nk_cross_packed_column_bf16_sapphireamx_(b_packed, column), depth);
            nk_copy_bytes_((nk_byte_t *)result_row + column * sizeof(stored), &stored, sizeof(stored));
        }
    }
}

#pragma endregion BF16 Packed

#pragma region BF16 Symmetric

NUMKONG_INLINE void nk_angulars_symmetric_finalize_bf16_sapphireamx_(nk_bf16_t const *vectors, nk_size_t vector_count,
                                                                     nk_size_t depth, nk_size_t stride_elements,
                                                                     nk_f32_t *result, nk_size_t result_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_dots_reduce_sumsq_bf16_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_bf16_t));
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }

    // 256-column chunks with cached norms
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_bf16_skylake_(vectors + col * stride_elements,
                                                                                       depth, sizeof(nk_bf16_t));
        int const chunk_in_range = nk_cross_all_in_range_bf16_serial_(column_norms_cache, chunk_end - chunk_start,
                                                                      depth);

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)r_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_angulars_row_f32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                     row_norm, chunk_end - col_start);
                if (!chunk_in_range || !nk_cross_norms_in_range_bf16_serial_(row_norm, row_norm, depth))
                    nk_cross_rescan_symmetric_bf16_serial_(
                        nk_kernel_angular_k, vectors + row * stride_elements, row_norm,
                        vectors + col_start * stride_elements, stride_elements * sizeof(nk_bf16_t),
                        column_norms_cache + col_start - chunk_start, chunk_end - col_start, depth, r_row + col_start);
            }
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_bf16_sapphireamx_(nk_bf16_t const *vectors, nk_size_t vector_count,
                                                                       nk_size_t depth, nk_size_t stride_elements,
                                                                       nk_f32_t *result, nk_size_t result_stride,
                                                                       nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_dots_reduce_sumsq_bf16_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_bf16_t));
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }

    // 256-column chunks with cached norms
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_bf16_skylake_(vectors + col * stride_elements,
                                                                                       depth, sizeof(nk_bf16_t));
        int const chunk_in_range = nk_cross_all_in_range_bf16_serial_(column_norms_cache, chunk_end - chunk_start,
                                                                      depth);

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)r_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_euclideans_row_f32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                       row_norm, chunk_end - col_start);
                if (!chunk_in_range || !nk_cross_norms_in_range_bf16_serial_(row_norm, row_norm, depth))
                    nk_cross_rescan_symmetric_bf16_serial_(
                        nk_kernel_euclidean_k, vectors + row * stride_elements, row_norm,
                        vectors + col_start * stride_elements, stride_elements * sizeof(nk_bf16_t),
                        column_norms_cache + col_start - chunk_start, chunk_end - col_start, depth, r_row + col_start);
            }
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

#pragma endregion BF16 Symmetric

#pragma region I8 Packed

NUMKONG_INLINE void nk_angulars_packed_finalize_i8_sapphireamx_(nk_i8_t const *a, void const *b_packed, nk_f32_t *c,
                                                                nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_size_t a_stride_elements, nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_u32_t const *b_norms = (nk_u32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_u32_t query_norm_sq = nk_dots_reduce_sumsq_i8_skylake_(a + row * a_stride_elements, depth, sizeof(nk_i8_t));
        nk_angulars_row_i32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                             columns);
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_i8_sapphireamx_(nk_i8_t const *a, void const *b_packed, nk_f32_t *c,
                                                                  nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_size_t a_stride_elements, nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_u32_t const *b_norms = (nk_u32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_u32_t query_norm_sq = nk_dots_reduce_sumsq_i8_skylake_(a + row * a_stride_elements, depth, sizeof(nk_i8_t));
        nk_euclideans_row_i32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                               columns);
    }
}

#pragma endregion I8 Packed

#pragma region I8 Symmetric

NUMKONG_INLINE void nk_angulars_symmetric_finalize_i8_sapphireamx_(nk_i8_t const *vectors, nk_size_t vector_count,
                                                                   nk_size_t depth, nk_size_t stride_elements,
                                                                   nk_f32_t *result, nk_size_t result_stride,
                                                                   nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal (stored as u32 reinterpreted in f32 slot)
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_u32_t *result_row_norms = (nk_u32_t *)((nk_byte_t *)result + row * result_stride);
        {
            nk_u32_t const norm = nk_dots_reduce_sumsq_i8_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_i8_t));
            nk_copy_bytes_((nk_byte_t *)result_row_norms + row * sizeof(norm), &norm, sizeof(norm));
        }
    }

    // 256-column chunks with cached norms
    nk_u32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_i8_skylake_(vectors + col * stride_elements,
                                                                                     depth, sizeof(nk_i8_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            nk_u32_t query_norm_sq;
            nk_copy_bytes_(&query_norm_sq, (nk_byte_t const *)r_row + row * sizeof(query_norm_sq),
                           sizeof(query_norm_sq));
            nk_angulars_row_i32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                 query_norm_sq, chunk_end - col_start);
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_i8_sapphireamx_(nk_i8_t const *vectors, nk_size_t vector_count,
                                                                     nk_size_t depth, nk_size_t stride_elements,
                                                                     nk_f32_t *result, nk_size_t result_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal (stored as u32 reinterpreted in f32 slot)
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_u32_t *result_row_norms = (nk_u32_t *)((nk_byte_t *)result + row * result_stride);
        {
            nk_u32_t const norm = nk_dots_reduce_sumsq_i8_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_i8_t));
            nk_copy_bytes_((nk_byte_t *)result_row_norms + row * sizeof(norm), &norm, sizeof(norm));
        }
    }

    // 256-column chunks with cached norms
    nk_u32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_i8_skylake_(vectors + col * stride_elements,
                                                                                     depth, sizeof(nk_i8_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            nk_u32_t query_norm_sq;
            nk_copy_bytes_(&query_norm_sq, (nk_byte_t const *)r_row + row * sizeof(query_norm_sq),
                           sizeof(query_norm_sq));
            nk_euclideans_row_i32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                   query_norm_sq, chunk_end - col_start);
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

#pragma endregion I8 Symmetric

#pragma region U8 Packed

NUMKONG_INLINE void nk_angulars_packed_finalize_u8_sapphireamx_(nk_u8_t const *a, void const *b_packed, nk_f32_t *c,
                                                                nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                nk_size_t a_stride_elements, nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_u32_t const *b_norms = (nk_u32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_u32_t query_norm_sq = nk_dots_reduce_sumsq_u8_skylake_(a + row * a_stride_elements, depth, sizeof(nk_u8_t));
        nk_angulars_row_u32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                             columns);
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_u8_sapphireamx_(nk_u8_t const *a, void const *b_packed, nk_f32_t *c,
                                                                  nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_size_t a_stride_elements, nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_u32_t const *b_norms = (nk_u32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_u32_t query_norm_sq = nk_dots_reduce_sumsq_u8_skylake_(a + row * a_stride_elements, depth, sizeof(nk_u8_t));
        nk_euclideans_row_u32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                               columns);
    }
}

#pragma endregion U8 Packed

#pragma region U8 Symmetric

NUMKONG_INLINE void nk_angulars_symmetric_finalize_u8_sapphireamx_(nk_u8_t const *vectors, nk_size_t vector_count,
                                                                   nk_size_t depth, nk_size_t stride_elements,
                                                                   nk_f32_t *result, nk_size_t result_stride,
                                                                   nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal (stored as u32 reinterpreted in f32 slot)
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_u32_t *result_row_norms = (nk_u32_t *)((nk_byte_t *)result + row * result_stride);
        {
            nk_u32_t const norm = nk_dots_reduce_sumsq_u8_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_u8_t));
            nk_copy_bytes_((nk_byte_t *)result_row_norms + row * sizeof(norm), &norm, sizeof(norm));
        }
    }

    // 256-column chunks with cached norms
    nk_u32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_u8_skylake_(vectors + col * stride_elements,
                                                                                     depth, sizeof(nk_u8_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            nk_u32_t query_norm_sq;
            nk_copy_bytes_(&query_norm_sq, (nk_byte_t const *)r_row + row * sizeof(query_norm_sq),
                           sizeof(query_norm_sq));
            nk_angulars_row_u32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                 query_norm_sq, chunk_end - col_start);
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_u8_sapphireamx_(nk_u8_t const *vectors, nk_size_t vector_count,
                                                                     nk_size_t depth, nk_size_t stride_elements,
                                                                     nk_f32_t *result, nk_size_t result_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal (stored as u32 reinterpreted in f32 slot)
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_u32_t *result_row_norms = (nk_u32_t *)((nk_byte_t *)result + row * result_stride);
        {
            nk_u32_t const norm = nk_dots_reduce_sumsq_u8_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_u8_t));
            nk_copy_bytes_((nk_byte_t *)result_row_norms + row * sizeof(norm), &norm, sizeof(norm));
        }
    }

    // 256-column chunks with cached norms
    nk_u32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_u8_skylake_(vectors + col * stride_elements,
                                                                                     depth, sizeof(nk_u8_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            nk_u32_t query_norm_sq;
            nk_copy_bytes_(&query_norm_sq, (nk_byte_t const *)r_row + row * sizeof(query_norm_sq),
                           sizeof(query_norm_sq));
            nk_euclideans_row_u32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                   query_norm_sq, chunk_end - col_start);
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

#pragma endregion U8 Symmetric

#pragma region E2M3 Packed

NUMKONG_INLINE void nk_angulars_packed_finalize_e2m3_sapphireamx_(nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c,
                                                                  nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_size_t a_stride_elements, nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_f32_t const *b_norms = (nk_f32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t query_norm_sq = nk_dots_reduce_sumsq_e2m3_skylake_(a + row * a_stride_elements, depth,
                                                                    sizeof(nk_e2m3_t));
        nk_angulars_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                             columns);
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_e2m3_sapphireamx_(nk_e2m3_t const *a, void const *b_packed,
                                                                    nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                    nk_size_t depth, nk_size_t a_stride_elements,
                                                                    nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_f32_t const *b_norms = (nk_f32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t query_norm_sq = nk_dots_reduce_sumsq_e2m3_skylake_(a + row * a_stride_elements, depth,
                                                                    sizeof(nk_e2m3_t));
        nk_euclideans_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                               columns);
    }
}

#pragma endregion E2M3 Packed

#pragma region E2M3 Symmetric

NUMKONG_INLINE void nk_angulars_symmetric_finalize_e2m3_sapphireamx_(nk_e2m3_t const *vectors, nk_size_t vector_count,
                                                                     nk_size_t depth, nk_size_t stride_elements,
                                                                     nk_f32_t *result, nk_size_t result_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_dots_reduce_sumsq_e2m3_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_e2m3_t));
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }

    // 256-column chunks with cached norms
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e2m3_skylake_(vectors + col * stride_elements,
                                                                                       depth, sizeof(nk_e2m3_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)r_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_angulars_row_f32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                     row_norm, chunk_end - col_start);
            }
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_e2m3_sapphireamx_(nk_e2m3_t const *vectors, nk_size_t vector_count,
                                                                       nk_size_t depth, nk_size_t stride_elements,
                                                                       nk_f32_t *result, nk_size_t result_stride,
                                                                       nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_dots_reduce_sumsq_e2m3_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_e2m3_t));
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }

    // 256-column chunks with cached norms
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e2m3_skylake_(vectors + col * stride_elements,
                                                                                       depth, sizeof(nk_e2m3_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)r_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_euclideans_row_f32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                       row_norm, chunk_end - col_start);
            }
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

#pragma endregion E2M3 Symmetric

#pragma region E2M1 Packed

NUMKONG_INLINE void nk_angulars_packed_finalize_e2m1_sapphireamx_(nk_e2m1x2_t const *a, void const *b_packed,
                                                                  nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                  nk_size_t depth, nk_size_t a_stride_elements,
                                                                  nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_f32_t const *b_norms = (nk_f32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t query_norm_sq = nk_dots_reduce_sumsq_e2m1_serial_(a + row * a_stride_elements, depth,
                                                                   sizeof(nk_e2m1x2_t));
        nk_angulars_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                             columns);
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_e2m1_sapphireamx_(nk_e2m1x2_t const *a, void const *b_packed,
                                                                    nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                    nk_size_t depth, nk_size_t a_stride_elements,
                                                                    nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_f32_t const *b_norms = (nk_f32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t query_norm_sq = nk_dots_reduce_sumsq_e2m1_serial_(a + row * a_stride_elements, depth,
                                                                   sizeof(nk_e2m1x2_t));
        nk_euclideans_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                               columns);
    }
}

#pragma endregion E2M1 Packed

#pragma region E2M1 Symmetric

NUMKONG_INLINE void nk_angulars_symmetric_finalize_e2m1_sapphireamx_(nk_e2m1x2_t const *vectors, nk_size_t vector_count,
                                                                     nk_size_t depth, nk_size_t stride_elements,
                                                                     nk_f32_t *result, nk_size_t result_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_dots_reduce_sumsq_e2m1_serial_(vectors + row * stride_elements, depth,
                                                                  sizeof(nk_e2m1x2_t));
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }

    // 256-column chunks with cached norms
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e2m1_serial_(vectors + col * stride_elements,
                                                                                      depth, sizeof(nk_e2m1x2_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)r_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_angulars_row_f32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                     row_norm, chunk_end - col_start);
            }
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_e2m1_sapphireamx_(nk_e2m1x2_t const *vectors,
                                                                       nk_size_t vector_count, nk_size_t depth,
                                                                       nk_size_t stride_elements, nk_f32_t *result,
                                                                       nk_size_t result_stride, nk_size_t rows_begin,
                                                                       nk_size_t rows_end) {

    // Cache row norms on diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_dots_reduce_sumsq_e2m1_serial_(vectors + row * stride_elements, depth,
                                                                  sizeof(nk_e2m1x2_t));
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }

    // 256-column chunks with cached norms
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e2m1_serial_(vectors + col * stride_elements,
                                                                                      depth, sizeof(nk_e2m1x2_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)r_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_euclideans_row_f32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                       row_norm, chunk_end - col_start);
            }
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

#pragma endregion E2M1 Symmetric

#pragma region E3M2 Packed

NUMKONG_INLINE void nk_angulars_packed_finalize_e3m2_sapphireamx_(nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c,
                                                                  nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                  nk_size_t a_stride_elements, nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_f32_t const *b_norms = (nk_f32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t query_norm_sq = nk_dots_reduce_sumsq_e3m2_skylake_(a + row * a_stride_elements, depth,
                                                                    sizeof(nk_e3m2_t));
        nk_angulars_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                             columns);
    }
}

NUMKONG_INLINE void nk_euclideans_packed_finalize_e3m2_sapphireamx_(nk_e3m2_t const *a, void const *b_packed,
                                                                    nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                    nk_size_t depth, nk_size_t a_stride_elements,
                                                                    nk_size_t c_stride) {
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_f32_t const *b_norms = (nk_f32_t const *)((char const *)b_packed + header->norms_byte_offset);
    for (nk_size_t row = 0; row < rows; row++) {
        nk_f32_t query_norm_sq = nk_dots_reduce_sumsq_e3m2_skylake_(a + row * a_stride_elements, depth,
                                                                    sizeof(nk_e3m2_t));
        nk_euclideans_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms, query_norm_sq,
                                               columns);
    }
}

#pragma endregion E3M2 Packed

#pragma region E3M2 Symmetric

NUMKONG_INLINE void nk_angulars_symmetric_finalize_e3m2_sapphireamx_(nk_e3m2_t const *vectors, nk_size_t vector_count,
                                                                     nk_size_t depth, nk_size_t stride_elements,
                                                                     nk_f32_t *result, nk_size_t result_stride,
                                                                     nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_dots_reduce_sumsq_e3m2_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_e3m2_t));
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }

    // 256-column chunks with cached norms
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e3m2_skylake_(vectors + col * stride_elements,
                                                                                       depth, sizeof(nk_e3m2_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)r_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_angulars_row_f32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                     row_norm, chunk_end - col_start);
            }
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

NUMKONG_INLINE void nk_euclideans_symmetric_finalize_e3m2_sapphireamx_(nk_e3m2_t const *vectors, nk_size_t vector_count,
                                                                       nk_size_t depth, nk_size_t stride_elements,
                                                                       nk_f32_t *result, nk_size_t result_stride,
                                                                       nk_size_t rows_begin, nk_size_t rows_end) {

    // Cache row norms on diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_dots_reduce_sumsq_e3m2_skylake_(vectors + row * stride_elements, depth,
                                                                   sizeof(nk_e3m2_t));
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }

    // 256-column chunks with cached norms
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t chunk_end = chunk_start + 256 < vector_count ? chunk_start + 256 : vector_count;
        for (nk_size_t col = chunk_start; col < chunk_end; col++)
            column_norms_cache[col - chunk_start] = nk_dots_reduce_sumsq_e3m2_skylake_(vectors + col * stride_elements,
                                                                                       depth, sizeof(nk_e3m2_t));

        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_f32_t *r_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_size_t col_start = chunk_start > row + 1 ? chunk_start : row + 1;
            if (col_start >= chunk_end) continue;
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)r_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_euclideans_row_f32dots_sapphireamx_(r_row + col_start, column_norms_cache + col_start - chunk_start,
                                                       row_norm, chunk_end - col_start);
            }
        }
    }

    // Zero diagonal
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = 0;
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
}

#pragma endregion E3M2 Symmetric

#if NUMKONG_TARGET_SAPPHIREAMX
#if NUMKONG_FAMILY_SPATIALS

NUMKONG_API nk_status_t nk_angulars_packed_workspace_bf16_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_bf16_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                        nk_size_t depth, nk_workspace_t *workspace,
                                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_bf16_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                         nk_size_t rows_begin, nk_size_t rows_end,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_bf16_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                           nk_size_t rows_begin, nk_size_t rows_end,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_bf16_sapphireamx( //
    nk_bf16_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_bf16_t);
    nk_status_t const status = nk_gemm_packed_bf16_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_angulars_packed_finalize_bf16_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_bf16_sapphireamx( //
    nk_bf16_t const *a, void const *b_packed, nk_f32_t *c,     //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,        //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_bf16_t);
    nk_status_t const status = nk_gemm_packed_bf16_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_euclideans_packed_finalize_bf16_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_bf16_sapphireamx( //
    nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_bf16_t);
    nk_status_t const status = nk_gram_bf16_sapphireamx_(vectors, vector_count, depth, stride, (nk_f32_t *)result,
                                                         result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_angulars_symmetric_finalize_bf16_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                     result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_bf16_sapphireamx( //
    nk_bf16_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_bf16_t);
    nk_status_t const status = nk_gram_bf16_sapphireamx_(vectors, vector_count, depth, stride, (nk_f32_t *)result,
                                                         result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_euclideans_symmetric_finalize_bf16_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                       result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_i8_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                    nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_i8_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_i8_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                       nk_size_t rows_begin, nk_size_t rows_end,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_i8_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                         nk_size_t rows_begin, nk_size_t rows_end,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_i8_sapphireamx( //
    nk_i8_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_i8_t);
    nk_status_t const status = nk_gemm_packed_i8_sapphireamx_(a, b_packed, (nk_i32_t *)c, rows, columns, depth,
                                                              a_stride, c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_angulars_packed_finalize_i8_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_i8_sapphireamx( //
    nk_i8_t const *a, void const *b_packed, nk_f32_t *c,     //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_i8_t);
    nk_status_t const status = nk_gemm_packed_i8_sapphireamx_(a, b_packed, (nk_i32_t *)c, rows, columns, depth,
                                                              a_stride, c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_euclideans_packed_finalize_i8_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_i8_sapphireamx( //
    nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_i8_t);
    nk_status_t const status = nk_gram_i8_sapphireamx_(vectors, vector_count, depth, stride, (nk_i32_t *)result,
                                                       result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_angulars_symmetric_finalize_i8_sapphireamx_(vectors, vector_count, depth, stride_elements, result, result_stride,
                                                   rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_i8_sapphireamx( //
    nk_i8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_i8_t);
    nk_status_t const status = nk_gram_i8_sapphireamx_(vectors, vector_count, depth, stride, (nk_i32_t *)result,
                                                       result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_euclideans_symmetric_finalize_i8_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                     result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_u8_sapphireamx(nk_size_t rows, nk_size_t columns, nk_size_t depth,
                                                                    nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_u8_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_u8_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                       nk_size_t rows_begin, nk_size_t rows_end,
                                                                       nk_workspace_t *workspace, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_u8_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                         nk_size_t rows_begin, nk_size_t rows_end,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_u8_sapphireamx( //
    nk_u8_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,    //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_u8_t);
    nk_status_t const status = nk_gemm_packed_u8_sapphireamx_(a, b_packed, (nk_u32_t *)c, rows, columns, depth,
                                                              a_stride, c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_angulars_packed_finalize_u8_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_u8_sapphireamx( //
    nk_u8_t const *a, void const *b_packed, nk_f32_t *c,     //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_u8_t);
    nk_status_t const status = nk_gemm_packed_u8_sapphireamx_(a, b_packed, (nk_u32_t *)c, rows, columns, depth,
                                                              a_stride, c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_euclideans_packed_finalize_u8_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_u8_sapphireamx( //
    nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_u8_t);
    nk_status_t const status = nk_gram_u8_sapphireamx_(vectors, vector_count, depth, stride, (nk_u32_t *)result,
                                                       result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_angulars_symmetric_finalize_u8_sapphireamx_(vectors, vector_count, depth, stride_elements, result, result_stride,
                                                   rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_u8_sapphireamx( //
    nk_u8_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_u8_t);
    nk_status_t const status = nk_gram_u8_sapphireamx_(vectors, vector_count, depth, stride, (nk_u32_t *)result,
                                                       result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_euclideans_symmetric_finalize_u8_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                     result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e4m3_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e4m3_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                        nk_size_t depth, nk_workspace_t *workspace,
                                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e4m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                         nk_size_t rows_begin, nk_size_t rows_end,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e4m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                           nk_size_t rows_begin, nk_size_t rows_end,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e4m3_sapphireamx( //
    nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const status = nk_gemm_packed_e4m3_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k) return status;
    nk_f32_t const *b_norms = nk_dots_bf16_packed_norms_sapphireamx_(b_packed);
    for (nk_size_t row = 0; row < rows; row++)
        nk_angulars_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms,
                                             nk_e4m3_sumsq_sapphireamx_(a, a_stride, row, depth), columns);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e4m3_sapphireamx( //
    nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_status_t const status = nk_gram_e4m3_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride,
                                                         rows_begin, rows_end);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_e4m3_sumsq_sapphireamx_(vectors, stride, row, depth);
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        for (nk_size_t column = chunk_start; column < chunk_end; column++)
            column_norms_cache[column - chunk_start] = nk_e4m3_sumsq_sapphireamx_(vectors, stride, column, depth);
        nk_angulars_symmetric_chunk_f32dots_sapphireamx_(result, result_stride, column_norms_cache, chunk_start,
                                                         chunk_end, rows_begin, rows_end);
    }
    nk_symmetric_zero_diagonal_f32_sapphireamx_(result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e4m3_sapphireamx( //
    nk_e4m3_t const *a, void const *b_packed, nk_f32_t *c,     //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,        //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const status = nk_gemm_packed_e4m3_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k) return status;
    nk_f32_t const *b_norms = nk_dots_bf16_packed_norms_sapphireamx_(b_packed);
    for (nk_size_t row = 0; row < rows; row++)
        nk_euclideans_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms,
                                               nk_e4m3_sumsq_sapphireamx_(a, a_stride, row, depth), columns);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e4m3_sapphireamx( //
    nk_e4m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_status_t const status = nk_gram_e4m3_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride,
                                                         rows_begin, rows_end);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_e4m3_sumsq_sapphireamx_(vectors, stride, row, depth);
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        for (nk_size_t column = chunk_start; column < chunk_end; column++)
            column_norms_cache[column - chunk_start] = nk_e4m3_sumsq_sapphireamx_(vectors, stride, column, depth);
        nk_euclideans_symmetric_chunk_f32dots_sapphireamx_(result, result_stride, column_norms_cache, chunk_start,
                                                           chunk_end, rows_begin, rows_end);
    }
    nk_symmetric_zero_diagonal_f32_sapphireamx_(result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e5m2_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e5m2_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                        nk_size_t depth, nk_workspace_t *workspace,
                                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e5m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                         nk_size_t rows_begin, nk_size_t rows_end,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e5m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                           nk_size_t rows_begin, nk_size_t rows_end,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e5m2_sapphireamx( //
    nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const status = nk_gemm_packed_e5m2_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k) return status;
    nk_f32_t const *b_norms = nk_dots_bf16_packed_norms_sapphireamx_(b_packed);
    for (nk_size_t row = 0; row < rows; row++)
        nk_angulars_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms,
                                             nk_e5m2_sumsq_sapphireamx_(a, a_stride, row, depth), columns);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e5m2_sapphireamx( //
    nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_status_t const status = nk_gram_e5m2_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride,
                                                         rows_begin, rows_end);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_e5m2_sumsq_sapphireamx_(vectors, stride, row, depth);
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        for (nk_size_t column = chunk_start; column < chunk_end; column++)
            column_norms_cache[column - chunk_start] = nk_e5m2_sumsq_sapphireamx_(vectors, stride, column, depth);
        nk_angulars_symmetric_chunk_f32dots_sapphireamx_(result, result_stride, column_norms_cache, chunk_start,
                                                         chunk_end, rows_begin, rows_end);
    }
    nk_symmetric_zero_diagonal_f32_sapphireamx_(result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e5m2_sapphireamx( //
    nk_e5m2_t const *a, void const *b_packed, nk_f32_t *c,     //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,        //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_status_t const status = nk_gemm_packed_e5m2_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k) return status;
    nk_f32_t const *b_norms = nk_dots_bf16_packed_norms_sapphireamx_(b_packed);
    for (nk_size_t row = 0; row < rows; row++)
        nk_euclideans_row_f32dots_sapphireamx_((nk_f32_t *)((nk_byte_t *)c + row * c_stride), b_norms,
                                               nk_e5m2_sumsq_sapphireamx_(a, a_stride, row, depth), columns);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e5m2_sapphireamx( //
    nk_e5m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_status_t const status = nk_gram_e5m2_sapphireamx_(vectors, vector_count, depth, stride, result, result_stride,
                                                         rows_begin, rows_end);
    if (status != nk_success_k) return status;
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_f32_t const stored = nk_e5m2_sumsq_sapphireamx_(vectors, stride, row, depth);
        nk_copy_bytes_((nk_byte_t *)result + row * result_stride + row * sizeof(stored), &stored, sizeof(stored));
    }
    nk_f32_t column_norms_cache[256];
    for (nk_size_t chunk_start = 0; chunk_start < vector_count; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        for (nk_size_t column = chunk_start; column < chunk_end; column++)
            column_norms_cache[column - chunk_start] = nk_e5m2_sumsq_sapphireamx_(vectors, stride, column, depth);
        nk_euclideans_symmetric_chunk_f32dots_sapphireamx_(result, result_stride, column_norms_cache, chunk_start,
                                                           chunk_end, rows_begin, rows_end);
    }
    nk_symmetric_zero_diagonal_f32_sapphireamx_(result, result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_nvfp4_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3)) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_nvfp4_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                         nk_size_t depth, nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3)) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_nvfp4_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                          nk_size_t rows_begin, nk_size_t rows_end,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3)) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_nvfp4_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                                            nk_workspace_t *workspace,
                                                                            nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3)) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_nvfp4_sapphireamx(nk_nvfp4_cref_t const *a, void const *b_packed,
                                                             nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_cross_operand_t const a_unpacked = nk_cross_operand_serial_(nk_nvfp4_k, a, a_stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)a_unpacked.elements;
    nk_ue4m3_t const *scales = (nk_ue4m3_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_f32_t const tensor_scale = nk_cross_tensor_scale_serial_(a_unpacked.tensor_scale);
    nk_status_t const status = nk_gemm_packed_nvfp4_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                 a_stride, scales_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_nvfp4_sapphireamx_(b_packed, header->columns,
                                                                                       depth);
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(tensor_scale, header->tensor_scale);
    nk_cross_tensor_factor_t const a_factor = nk_cross_tensor_factor_serial_(tensor_scale, tensor_scale);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_f32_t const row_norm = nk_nvfp4_sumsq_sapphireamx_(values, a_stride, scales, scales_stride, row_base, row,
                                                              depth) *
                                  a_factor.mantissa;
        nk_f32_t *c_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_angulars_scaled_finish_row_sapphireamx_(c_row, columns, factor.mantissa, row_base + a_factor.exponent / 2,
                                                   b.exponents, row_norm, b.norms);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_nvfp4_sapphireamx(nk_nvfp4_cref_t const *vectors, nk_size_t vector_count,
                                                                nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                                nk_size_t result_stride, nk_size_t rows_begin,
                                                                nk_size_t rows_end, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_cross_operand_t const vectors_unpacked = nk_cross_operand_serial_(nk_nvfp4_k, vectors, stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)vectors_unpacked.elements;
    nk_ue4m3_t const *scales = (nk_ue4m3_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_f32_t const tensor_scale = nk_cross_tensor_scale_serial_(vectors_unpacked.tensor_scale);
    nk_status_t const status = nk_gram_nvfp4_sapphireamx_(values, scales, vector_count, depth, stride, scales_stride,
                                                          result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(tensor_scale, tensor_scale);
    nk_i32_t column_exponents[256 + 4] = {0};
    nk_f32_t column_norms[256 + 4] = {0};

    // Normalized metrics keep each row's norm on its diagonal until the end
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, row, depth, &spread);
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] =
            nk_nvfp4_sumsq_sapphireamx_(values, stride, scales, scales_stride, base, row, depth) * factor.mantissa;
    }
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base + factor.exponent / 2;
            column_norms[column - chunk_start] = nk_nvfp4_sumsq_sapphireamx_(values, stride, scales, scales_stride,
                                                                             base, column, depth) *
                                                 factor.mantissa;
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 1 ? chunk_start : row + 1;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_angulars_scaled_finish_row_sapphireamx_(result_row + column_first, chunk_end - column_first,
                                                           factor.mantissa, row_base + factor.exponent / 2,
                                                           column_exponents + (column_first - chunk_start), row_norm,
                                                           column_norms + (column_first - chunk_start));
            }
        }
    }
    for (nk_size_t row = rows_begin; row < rows_end; row++)
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_nvfp4_sapphireamx(nk_nvfp4_cref_t const *a, void const *b_packed,
                                                               nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                               nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                                               void *workspace, nk_size_t workspace_bytes,
                                                               nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_cross_operand_t const a_unpacked = nk_cross_operand_serial_(nk_nvfp4_k, a, a_stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)a_unpacked.elements;
    nk_ue4m3_t const *scales = (nk_ue4m3_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_f32_t const tensor_scale = nk_cross_tensor_scale_serial_(a_unpacked.tensor_scale);
    nk_status_t const status = nk_gemm_packed_nvfp4_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                 a_stride, scales_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_nvfp4_sapphireamx_(b_packed, header->columns,
                                                                                       depth);
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(tensor_scale, header->tensor_scale);
    nk_cross_tensor_factor_t const a_factor = nk_cross_tensor_factor_serial_(tensor_scale, tensor_scale);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_f32_t const row_norm = nk_nvfp4_sumsq_sapphireamx_(values, a_stride, scales, scales_stride, row_base, row,
                                                              depth) *
                                  a_factor.mantissa;
        nk_f32_t *c_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_euclideans_scaled_finish_row_sapphireamx_(c_row, columns, factor.mantissa, row_base + a_factor.exponent / 2,
                                                     b.exponents, row_norm, b.norms);
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_nvfp4_sapphireamx(nk_nvfp4_cref_t const *vectors,
                                                                  nk_size_t vector_count, nk_size_t depth,
                                                                  nk_size_t stride, nk_f32_t *result,
                                                                  nk_size_t result_stride, nk_size_t rows_begin,
                                                                  nk_size_t rows_end, void *workspace,
                                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE4M3)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_cross_operand_t const vectors_unpacked = nk_cross_operand_serial_(nk_nvfp4_k, vectors, stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)vectors_unpacked.elements;
    nk_ue4m3_t const *scales = (nk_ue4m3_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_f32_t const tensor_scale = nk_cross_tensor_scale_serial_(vectors_unpacked.tensor_scale);
    nk_status_t const status = nk_gram_nvfp4_sapphireamx_(values, scales, vector_count, depth, stride, scales_stride,
                                                          result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_cross_tensor_factor_t const factor = nk_cross_tensor_factor_serial_(tensor_scale, tensor_scale);
    nk_i32_t column_exponents[256 + 4] = {0};
    nk_f32_t column_norms[256 + 4] = {0};

    // Normalized metrics keep each row's norm on its diagonal until the end
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, row, depth, &spread);
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] =
            nk_nvfp4_sumsq_sapphireamx_(values, stride, scales, scales_stride, base, row, depth) * factor.mantissa;
    }
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base + factor.exponent / 2;
            column_norms[column - chunk_start] = nk_nvfp4_sumsq_sapphireamx_(values, stride, scales, scales_stride,
                                                                             base, column, depth) *
                                                 factor.mantissa;
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 1 ? chunk_start : row + 1;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_nvfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_euclideans_scaled_finish_row_sapphireamx_(result_row + column_first, chunk_end - column_first,
                                                             factor.mantissa, row_base + factor.exponent / 2,
                                                             column_exponents + (column_first - chunk_start), row_norm,
                                                             column_norms + (column_first - chunk_start));
            }
        }
    }
    for (nk_size_t row = rows_begin; row < rows_end; row++)
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_mxfp4_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                       nk_size_t depth, nk_workspace_t *workspace,
                                                                       nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_mxfp4_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                         nk_size_t depth, nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_mxfp4_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                          nk_size_t rows_begin, nk_size_t rows_end,
                                                                          nk_workspace_t *workspace,
                                                                          nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_mxfp4_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                            nk_size_t rows_begin, nk_size_t rows_end,
                                                                            nk_workspace_t *workspace,
                                                                            nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_mxfp4_sapphireamx(nk_mxfp4_cref_t const *a, void const *b_packed,
                                                             nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                             nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                                             void *workspace, nk_size_t workspace_bytes,
                                                             nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_cross_operand_t const a_unpacked = nk_cross_operand_serial_(nk_mxfp4_k, a, a_stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)a_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_status_t const status = nk_gemm_packed_mxfp4_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                 a_stride, scales_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_mxfp4_sapphireamx_(b_packed, header->columns,
                                                                                       depth);
    nk_i32_t const column_spread_max = nk_dots_scaled_spread_max_sapphireamx_(b.spreads, b.padded);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_mxfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_f32_t const row_norm = nk_mxfp4_sumsq_sapphireamx_(values, a_stride, scales, scales_stride, row_base, row,
                                                              depth);
        nk_f32_t *c_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_angulars_scaled_finish_row_sapphireamx_(c_row, columns, 1, row_base, b.exponents, row_norm, b.norms);
        if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                 nk_dots_spread_limit_mxfp4_sapphireamx_k))
            continue;
        for (nk_size_t column = 0; column < columns; column++) {
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, b.spreads[column], 1,
                                                     nk_dots_spread_limit_mxfp4_sapphireamx_k))
                continue;
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_dots_scaled_exact_mxfp4_sapphireamx_(
                &b, column, (nk_u8_t const *)values + row * a_stride, (nk_u8_t const *)scales + row * scales_stride,
                depth, &a_sumsq, &b_sumsq);
            nk_f32_t const finished = nk_angular_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
            nk_copy_bytes_((nk_byte_t *)c_row + column * sizeof(finished), &finished, sizeof(finished));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_mxfp4_sapphireamx(nk_mxfp4_cref_t const *vectors, nk_size_t vector_count,
                                                                nk_size_t depth, nk_size_t stride, nk_f32_t *result,
                                                                nk_size_t result_stride, nk_size_t rows_begin,
                                                                nk_size_t rows_end, void *workspace,
                                                                nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_cross_operand_t const vectors_unpacked = nk_cross_operand_serial_(nk_mxfp4_k, vectors, stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)vectors_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_status_t const status = nk_gram_mxfp4_sapphireamx_(values, scales, vector_count, depth, stride, scales_stride,
                                                          result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_i32_t column_exponents[256 + 4] = {0};
    nk_i32_t column_spreads[256] = {0};
    nk_f32_t column_norms[256 + 4] = {0};

    // Normalized metrics keep each row's norm on its diagonal until the end
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_mxfp4_base_sapphireamx_(scales, scales_stride, row, depth, &spread);
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = nk_mxfp4_sumsq_sapphireamx_(
            values, stride, scales, scales_stride, base, row, depth);
    }
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        nk_i32_t column_spread_max = 0;
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_mxfp4_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base;
            column_spreads[column - chunk_start] = spread;
            column_spread_max = spread > column_spread_max ? spread : column_spread_max;
            column_norms[column - chunk_start] = nk_mxfp4_sumsq_sapphireamx_(values, stride, scales, scales_stride,
                                                                             base, column, depth);
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 1 ? chunk_start : row + 1;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_mxfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_angulars_scaled_finish_row_sapphireamx_(result_row + column_first, chunk_end - column_first, 1,
                                                           row_base, column_exponents + (column_first - chunk_start),
                                                           row_norm, column_norms + (column_first - chunk_start));
            }
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                     nk_dots_spread_limit_mxfp4_sapphireamx_k))
                continue;
            for (nk_size_t column = column_first; column < chunk_end; column++) {
                if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spreads[column - chunk_start], 1,
                                                         nk_dots_spread_limit_mxfp4_sapphireamx_k))
                    continue;
                nk_cross_wide_sum_t row_sumsq, column_sumsq;
                nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp4_serial_(
                    (nk_u8_t const *)values + row * stride, (nk_u8_t const *)scales + row * scales_stride,
                    (nk_u8_t const *)values + column * stride, (nk_u8_t const *)scales + column * scales_stride, depth,
                    &row_sumsq, &column_sumsq);
                nk_f32_t const finished = nk_angular_from_wide_f32_serial_(dot, row_sumsq, column_sumsq);
                nk_copy_bytes_((nk_byte_t *)result_row + column * sizeof(finished), &finished, sizeof(finished));
            }
        }
    }
    for (nk_size_t row = rows_begin; row < rows_end; row++)
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_mxfp4_sapphireamx(nk_mxfp4_cref_t const *a, void const *b_packed,
                                                               nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                               nk_size_t depth, nk_size_t a_stride, nk_size_t c_stride,
                                                               void *workspace, nk_size_t workspace_bytes,
                                                               nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_cross_operand_t const a_unpacked = nk_cross_operand_serial_(nk_mxfp4_k, a, a_stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)a_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_status_t const status = nk_gemm_packed_mxfp4_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                 a_stride, scales_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_mxfp4_sapphireamx_(b_packed, header->columns,
                                                                                       depth);
    nk_i32_t const column_spread_max = nk_dots_scaled_spread_max_sapphireamx_(b.spreads, b.padded);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_mxfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_f32_t const row_norm = nk_mxfp4_sumsq_sapphireamx_(values, a_stride, scales, scales_stride, row_base, row,
                                                              depth);
        nk_f32_t *c_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_euclideans_scaled_finish_row_sapphireamx_(c_row, columns, 1, row_base, b.exponents, row_norm, b.norms);
        if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                 nk_dots_spread_limit_mxfp4_sapphireamx_k))
            continue;
        for (nk_size_t column = 0; column < columns; column++) {
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, b.spreads[column], 1,
                                                     nk_dots_spread_limit_mxfp4_sapphireamx_k))
                continue;
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_dots_scaled_exact_mxfp4_sapphireamx_(
                &b, column, (nk_u8_t const *)values + row * a_stride, (nk_u8_t const *)scales + row * scales_stride,
                depth, &a_sumsq, &b_sumsq);
            nk_f32_t const finished = nk_euclidean_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
            nk_copy_bytes_((nk_byte_t *)c_row + column * sizeof(finished), &finished, sizeof(finished));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_mxfp4_sapphireamx(nk_mxfp4_cref_t const *vectors,
                                                                  nk_size_t vector_count, nk_size_t depth,
                                                                  nk_size_t stride, nk_f32_t *result,
                                                                  nk_size_t result_stride, nk_size_t rows_begin,
                                                                  nk_size_t rows_end, void *workspace,
                                                                  nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E2M1 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_cross_operand_t const vectors_unpacked = nk_cross_operand_serial_(nk_mxfp4_k, vectors, stride);
    nk_e2m1x2_t const *values = (nk_e2m1x2_t const *)vectors_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_status_t const status = nk_gram_mxfp4_sapphireamx_(values, scales, vector_count, depth, stride, scales_stride,
                                                          result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_i32_t column_exponents[256 + 4] = {0};
    nk_i32_t column_spreads[256] = {0};
    nk_f32_t column_norms[256 + 4] = {0};

    // Normalized metrics keep each row's norm on its diagonal until the end
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_mxfp4_base_sapphireamx_(scales, scales_stride, row, depth, &spread);
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = nk_mxfp4_sumsq_sapphireamx_(
            values, stride, scales, scales_stride, base, row, depth);
    }
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        nk_i32_t column_spread_max = 0;
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_mxfp4_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base;
            column_spreads[column - chunk_start] = spread;
            column_spread_max = spread > column_spread_max ? spread : column_spread_max;
            column_norms[column - chunk_start] = nk_mxfp4_sumsq_sapphireamx_(values, stride, scales, scales_stride,
                                                                             base, column, depth);
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 1 ? chunk_start : row + 1;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_mxfp4_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_euclideans_scaled_finish_row_sapphireamx_(result_row + column_first, chunk_end - column_first, 1,
                                                             row_base, column_exponents + (column_first - chunk_start),
                                                             row_norm, column_norms + (column_first - chunk_start));
            }
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                     nk_dots_spread_limit_mxfp4_sapphireamx_k))
                continue;
            for (nk_size_t column = column_first; column < chunk_end; column++) {
                if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spreads[column - chunk_start], 1,
                                                         nk_dots_spread_limit_mxfp4_sapphireamx_k))
                    continue;
                nk_cross_wide_sum_t row_sumsq, column_sumsq;
                nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp4_serial_(
                    (nk_u8_t const *)values + row * stride, (nk_u8_t const *)scales + row * scales_stride,
                    (nk_u8_t const *)values + column * stride, (nk_u8_t const *)scales + column * scales_stride, depth,
                    &row_sumsq, &column_sumsq);
                nk_f32_t const finished = nk_euclidean_from_wide_f32_serial_(dot, row_sumsq, column_sumsq);
                nk_copy_bytes_((nk_byte_t *)result_row + column * sizeof(finished), &finished, sizeof(finished));
            }
        }
    }
    for (nk_size_t row = rows_begin; row < rows_end; row++)
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_mxfp8e4m3_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                           nk_size_t depth, nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_mxfp8e4m3_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                             nk_size_t depth, nk_workspace_t *workspace,
                                                                             nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_mxfp8e4m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_mxfp8e4m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                                nk_size_t rows_begin,
                                                                                nk_size_t rows_end,
                                                                                nk_workspace_t *workspace,
                                                                                nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_mxfp8e4m3_sapphireamx(nk_mxfp8e4m3_cref_t const *a, void const *b_packed,
                                                                 nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                 nk_size_t depth, nk_size_t a_stride,
                                                                 nk_size_t c_stride, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_cross_operand_t const a_unpacked = nk_cross_operand_serial_(nk_mxfp8e4m3_k, a, a_stride);
    nk_e4m3_t const *values = (nk_e4m3_t const *)a_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_status_t const status = nk_gemm_packed_mxfp8e4m3_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                     a_stride, scales_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_mxfp8e4m3_sapphireamx_(b_packed, header->columns,
                                                                                           depth);
    nk_i32_t const column_spread_max = nk_dots_scaled_spread_max_sapphireamx_(b.spreads, b.padded);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_mxfp8e4m3_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_f32_t const row_norm = nk_mxfp8e4m3_sumsq_sapphireamx_(values, a_stride, scales, scales_stride, row_base,
                                                                  row, depth);
        nk_f32_t *c_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_angulars_scaled_finish_row_sapphireamx_(c_row, columns, 1, row_base, b.exponents, row_norm, b.norms);
        if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                 nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k))
            continue;
        for (nk_size_t column = 0; column < columns; column++) {
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, b.spreads[column], 1,
                                                     nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k))
                continue;
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_dots_scaled_exact_mxfp8e4m3_sapphireamx_(
                &b, column, (nk_u8_t const *)values + row * a_stride, (nk_u8_t const *)scales + row * scales_stride,
                depth, &a_sumsq, &b_sumsq);
            nk_f32_t const finished = nk_angular_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
            nk_copy_bytes_((nk_byte_t *)c_row + column * sizeof(finished), &finished, sizeof(finished));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_mxfp8e4m3_sapphireamx(nk_mxfp8e4m3_cref_t const *vectors,
                                                                    nk_size_t vector_count, nk_size_t depth,
                                                                    nk_size_t stride, nk_f32_t *result,
                                                                    nk_size_t result_stride, nk_size_t rows_begin,
                                                                    nk_size_t rows_end, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_cross_operand_t const vectors_unpacked = nk_cross_operand_serial_(nk_mxfp8e4m3_k, vectors, stride);
    nk_e4m3_t const *values = (nk_e4m3_t const *)vectors_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_status_t const status = nk_gram_mxfp8e4m3_sapphireamx_(
        values, scales, vector_count, depth, stride, scales_stride, result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_i32_t column_exponents[256 + 4] = {0};
    nk_i32_t column_spreads[256] = {0};
    nk_f32_t column_norms[256 + 4] = {0};

    // Normalized metrics keep each row's norm on its diagonal until the end
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_mxfp8e4m3_base_sapphireamx_(scales, scales_stride, row, depth, &spread);
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = nk_mxfp8e4m3_sumsq_sapphireamx_(
            values, stride, scales, scales_stride, base, row, depth);
    }
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        nk_i32_t column_spread_max = 0;
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_mxfp8e4m3_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base;
            column_spreads[column - chunk_start] = spread;
            column_spread_max = spread > column_spread_max ? spread : column_spread_max;
            column_norms[column - chunk_start] = nk_mxfp8e4m3_sumsq_sapphireamx_(values, stride, scales, scales_stride,
                                                                                 base, column, depth);
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 1 ? chunk_start : row + 1;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_mxfp8e4m3_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_angulars_scaled_finish_row_sapphireamx_(result_row + column_first, chunk_end - column_first, 1,
                                                           row_base, column_exponents + (column_first - chunk_start),
                                                           row_norm, column_norms + (column_first - chunk_start));
            }
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                     nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k))
                continue;
            for (nk_size_t column = column_first; column < chunk_end; column++) {
                if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spreads[column - chunk_start], 1,
                                                         nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k))
                    continue;
                nk_cross_wide_sum_t row_sumsq, column_sumsq;
                nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp8e4m3_serial_(
                    (nk_u8_t const *)values + row * stride, (nk_u8_t const *)scales + row * scales_stride,
                    (nk_u8_t const *)values + column * stride, (nk_u8_t const *)scales + column * scales_stride, depth,
                    &row_sumsq, &column_sumsq);
                nk_f32_t const finished = nk_angular_from_wide_f32_serial_(dot, row_sumsq, column_sumsq);
                nk_copy_bytes_((nk_byte_t *)result_row + column * sizeof(finished), &finished, sizeof(finished));
            }
        }
    }
    for (nk_size_t row = rows_begin; row < rows_end; row++)
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_mxfp8e4m3_sapphireamx(nk_mxfp8e4m3_cref_t const *a, void const *b_packed,
                                                                   nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                   nk_size_t depth, nk_size_t a_stride,
                                                                   nk_size_t c_stride, void *workspace,
                                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_cross_operand_t const a_unpacked = nk_cross_operand_serial_(nk_mxfp8e4m3_k, a, a_stride);
    nk_e4m3_t const *values = (nk_e4m3_t const *)a_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_status_t const status = nk_gemm_packed_mxfp8e4m3_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                     a_stride, scales_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_mxfp8e4m3_sapphireamx_(b_packed, header->columns,
                                                                                           depth);
    nk_i32_t const column_spread_max = nk_dots_scaled_spread_max_sapphireamx_(b.spreads, b.padded);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_mxfp8e4m3_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_f32_t const row_norm = nk_mxfp8e4m3_sumsq_sapphireamx_(values, a_stride, scales, scales_stride, row_base,
                                                                  row, depth);
        nk_f32_t *c_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_euclideans_scaled_finish_row_sapphireamx_(c_row, columns, 1, row_base, b.exponents, row_norm, b.norms);
        if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                 nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k))
            continue;
        for (nk_size_t column = 0; column < columns; column++) {
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, b.spreads[column], 1,
                                                     nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k))
                continue;
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_dots_scaled_exact_mxfp8e4m3_sapphireamx_(
                &b, column, (nk_u8_t const *)values + row * a_stride, (nk_u8_t const *)scales + row * scales_stride,
                depth, &a_sumsq, &b_sumsq);
            nk_f32_t const finished = nk_euclidean_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
            nk_copy_bytes_((nk_byte_t *)c_row + column * sizeof(finished), &finished, sizeof(finished));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_mxfp8e4m3_sapphireamx(nk_mxfp8e4m3_cref_t const *vectors,
                                                                      nk_size_t vector_count, nk_size_t depth,
                                                                      nk_size_t stride, nk_f32_t *result,
                                                                      nk_size_t result_stride, nk_size_t rows_begin,
                                                                      nk_size_t rows_end, void *workspace,
                                                                      nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E4M3 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_cross_operand_t const vectors_unpacked = nk_cross_operand_serial_(nk_mxfp8e4m3_k, vectors, stride);
    nk_e4m3_t const *values = (nk_e4m3_t const *)vectors_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_status_t const status = nk_gram_mxfp8e4m3_sapphireamx_(
        values, scales, vector_count, depth, stride, scales_stride, result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_i32_t column_exponents[256 + 4] = {0};
    nk_i32_t column_spreads[256] = {0};
    nk_f32_t column_norms[256 + 4] = {0};

    // Normalized metrics keep each row's norm on its diagonal until the end
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_mxfp8e4m3_base_sapphireamx_(scales, scales_stride, row, depth, &spread);
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = nk_mxfp8e4m3_sumsq_sapphireamx_(
            values, stride, scales, scales_stride, base, row, depth);
    }
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        nk_i32_t column_spread_max = 0;
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_mxfp8e4m3_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base;
            column_spreads[column - chunk_start] = spread;
            column_spread_max = spread > column_spread_max ? spread : column_spread_max;
            column_norms[column - chunk_start] = nk_mxfp8e4m3_sumsq_sapphireamx_(values, stride, scales, scales_stride,
                                                                                 base, column, depth);
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 1 ? chunk_start : row + 1;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_mxfp8e4m3_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_euclideans_scaled_finish_row_sapphireamx_(result_row + column_first, chunk_end - column_first, 1,
                                                             row_base, column_exponents + (column_first - chunk_start),
                                                             row_norm, column_norms + (column_first - chunk_start));
            }
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                     nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k))
                continue;
            for (nk_size_t column = column_first; column < chunk_end; column++) {
                if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spreads[column - chunk_start], 1,
                                                         nk_dots_spread_limit_mxfp8e4m3_sapphireamx_k))
                    continue;
                nk_cross_wide_sum_t row_sumsq, column_sumsq;
                nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp8e4m3_serial_(
                    (nk_u8_t const *)values + row * stride, (nk_u8_t const *)scales + row * scales_stride,
                    (nk_u8_t const *)values + column * stride, (nk_u8_t const *)scales + column * scales_stride, depth,
                    &row_sumsq, &column_sumsq);
                nk_f32_t const finished = nk_euclidean_from_wide_f32_serial_(dot, row_sumsq, column_sumsq);
                nk_copy_bytes_((nk_byte_t *)result_row + column * sizeof(finished), &finished, sizeof(finished));
            }
        }
    }
    for (nk_size_t row = rows_begin; row < rows_end; row++)
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_mxfp8e5m2_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                           nk_size_t depth, nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_mxfp8e5m2_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                             nk_size_t depth, nk_workspace_t *workspace,
                                                                             nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_mxfp8e5m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                              nk_size_t rows_begin, nk_size_t rows_end,
                                                                              nk_workspace_t *workspace,
                                                                              nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_mxfp8e5m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                                nk_size_t rows_begin,
                                                                                nk_size_t rows_end,
                                                                                nk_workspace_t *workspace,
                                                                                nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_mxfp8e5m2_sapphireamx(nk_mxfp8e5m2_cref_t const *a, void const *b_packed,
                                                                 nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                 nk_size_t depth, nk_size_t a_stride,
                                                                 nk_size_t c_stride, void *workspace,
                                                                 nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_cross_operand_t const a_unpacked = nk_cross_operand_serial_(nk_mxfp8e5m2_k, a, a_stride);
    nk_e5m2_t const *values = (nk_e5m2_t const *)a_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_status_t const status = nk_gemm_packed_mxfp8e5m2_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                     a_stride, scales_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_mxfp8e5m2_sapphireamx_(b_packed, header->columns,
                                                                                           depth);
    nk_i32_t const column_spread_max = nk_dots_scaled_spread_max_sapphireamx_(b.spreads, b.padded);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_mxfp8e5m2_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_f32_t const row_norm = nk_mxfp8e5m2_sumsq_sapphireamx_(values, a_stride, scales, scales_stride, row_base,
                                                                  row, depth);
        nk_f32_t *c_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_angulars_scaled_finish_row_sapphireamx_(c_row, columns, 1, row_base, b.exponents, row_norm, b.norms);
        if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                 nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k))
            continue;
        for (nk_size_t column = 0; column < columns; column++) {
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, b.spreads[column], 1,
                                                     nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k))
                continue;
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_dots_scaled_exact_mxfp8e5m2_sapphireamx_(
                &b, column, (nk_u8_t const *)values + row * a_stride, (nk_u8_t const *)scales + row * scales_stride,
                depth, &a_sumsq, &b_sumsq);
            nk_f32_t const finished = nk_angular_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
            nk_copy_bytes_((nk_byte_t *)c_row + column * sizeof(finished), &finished, sizeof(finished));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_mxfp8e5m2_sapphireamx(nk_mxfp8e5m2_cref_t const *vectors,
                                                                    nk_size_t vector_count, nk_size_t depth,
                                                                    nk_size_t stride, nk_f32_t *result,
                                                                    nk_size_t result_stride, nk_size_t rows_begin,
                                                                    nk_size_t rows_end, void *workspace,
                                                                    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_cross_operand_t const vectors_unpacked = nk_cross_operand_serial_(nk_mxfp8e5m2_k, vectors, stride);
    nk_e5m2_t const *values = (nk_e5m2_t const *)vectors_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_status_t const status = nk_gram_mxfp8e5m2_sapphireamx_(
        values, scales, vector_count, depth, stride, scales_stride, result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_i32_t column_exponents[256 + 4] = {0};
    nk_i32_t column_spreads[256] = {0};
    nk_f32_t column_norms[256 + 4] = {0};

    // Normalized metrics keep each row's norm on its diagonal until the end
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_mxfp8e5m2_base_sapphireamx_(scales, scales_stride, row, depth, &spread);
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = nk_mxfp8e5m2_sumsq_sapphireamx_(
            values, stride, scales, scales_stride, base, row, depth);
    }
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        nk_i32_t column_spread_max = 0;
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_mxfp8e5m2_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base;
            column_spreads[column - chunk_start] = spread;
            column_spread_max = spread > column_spread_max ? spread : column_spread_max;
            column_norms[column - chunk_start] = nk_mxfp8e5m2_sumsq_sapphireamx_(values, stride, scales, scales_stride,
                                                                                 base, column, depth);
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 1 ? chunk_start : row + 1;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_mxfp8e5m2_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_angulars_scaled_finish_row_sapphireamx_(result_row + column_first, chunk_end - column_first, 1,
                                                           row_base, column_exponents + (column_first - chunk_start),
                                                           row_norm, column_norms + (column_first - chunk_start));
            }
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                     nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k))
                continue;
            for (nk_size_t column = column_first; column < chunk_end; column++) {
                if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spreads[column - chunk_start], 1,
                                                         nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k))
                    continue;
                nk_cross_wide_sum_t row_sumsq, column_sumsq;
                nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp8e5m2_serial_(
                    (nk_u8_t const *)values + row * stride, (nk_u8_t const *)scales + row * scales_stride,
                    (nk_u8_t const *)values + column * stride, (nk_u8_t const *)scales + column * scales_stride, depth,
                    &row_sumsq, &column_sumsq);
                nk_f32_t const finished = nk_angular_from_wide_f32_serial_(dot, row_sumsq, column_sumsq);
                nk_copy_bytes_((nk_byte_t *)result_row + column * sizeof(finished), &finished, sizeof(finished));
            }
        }
    }
    for (nk_size_t row = rows_begin; row < rows_end; row++)
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_mxfp8e5m2_sapphireamx(nk_mxfp8e5m2_cref_t const *a, void const *b_packed,
                                                                   nk_f32_t *c, nk_size_t rows, nk_size_t columns,
                                                                   nk_size_t depth, nk_size_t a_stride,
                                                                   nk_size_t c_stride, void *workspace,
                                                                   nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_cross_operand_t const a_unpacked = nk_cross_operand_serial_(nk_mxfp8e5m2_k, a, a_stride);
    nk_e5m2_t const *values = (nk_e5m2_t const *)a_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)a_unpacked.scales;
    nk_size_t const scales_stride = a_unpacked.scales_stride;
    nk_status_t const status = nk_gemm_packed_mxfp8e5m2_sapphireamx_(values, scales, b_packed, c, rows, columns, depth,
                                                                     a_stride, scales_stride, c_stride);
    if (status != nk_success_k) return status;
    nk_dots_amx_packed_header_t const *header = (nk_dots_amx_packed_header_t const *)b_packed;
    nk_dots_scaled_view_sapphireamx_t const b = nk_dots_scaled_view_mxfp8e5m2_sapphireamx_(b_packed, header->columns,
                                                                                           depth);
    nk_i32_t const column_spread_max = nk_dots_scaled_spread_max_sapphireamx_(b.spreads, b.padded);

    for (nk_size_t row = 0; row < rows; row++) {
        nk_i32_t row_spread;
        nk_i32_t const row_base = nk_mxfp8e5m2_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
        nk_f32_t const row_norm = nk_mxfp8e5m2_sumsq_sapphireamx_(values, a_stride, scales, scales_stride, row_base,
                                                                  row, depth);
        nk_f32_t *c_row = (nk_f32_t *)((nk_byte_t *)c + row * c_stride);
        nk_euclideans_scaled_finish_row_sapphireamx_(c_row, columns, 1, row_base, b.exponents, row_norm, b.norms);
        if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                 nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k))
            continue;
        for (nk_size_t column = 0; column < columns; column++) {
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, b.spreads[column], 1,
                                                     nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k))
                continue;
            nk_cross_wide_sum_t a_sumsq, b_sumsq;
            nk_cross_wide_sum_t const dot = nk_dots_scaled_exact_mxfp8e5m2_sapphireamx_(
                &b, column, (nk_u8_t const *)values + row * a_stride, (nk_u8_t const *)scales + row * scales_stride,
                depth, &a_sumsq, &b_sumsq);
            nk_f32_t const finished = nk_euclidean_from_wide_f32_serial_(dot, a_sumsq, b_sumsq);
            nk_copy_bytes_((nk_byte_t *)c_row + column * sizeof(finished), &finished, sizeof(finished));
        }
    }
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_mxfp8e5m2_sapphireamx(nk_mxfp8e5m2_cref_t const *vectors,
                                                                      nk_size_t vector_count, nk_size_t depth,
                                                                      nk_size_t stride, nk_f32_t *result,
                                                                      nk_size_t result_stride, nk_size_t rows_begin,
                                                                      nk_size_t rows_end, void *workspace,
                                                                      nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!(NUMKONG_DTYPE_E5M2 && NUMKONG_DTYPE_UE8M0)) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_cross_operand_t const vectors_unpacked = nk_cross_operand_serial_(nk_mxfp8e5m2_k, vectors, stride);
    nk_e5m2_t const *values = (nk_e5m2_t const *)vectors_unpacked.elements;
    nk_ue8m0_t const *scales = (nk_ue8m0_t const *)vectors_unpacked.scales;
    nk_size_t const scales_stride = vectors_unpacked.scales_stride;
    nk_status_t const status = nk_gram_mxfp8e5m2_sapphireamx_(
        values, scales, vector_count, depth, stride, scales_stride, result, result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_i32_t column_exponents[256 + 4] = {0};
    nk_i32_t column_spreads[256] = {0};
    nk_f32_t column_norms[256 + 4] = {0};

    // Normalized metrics keep each row's norm on its diagonal until the end
    for (nk_size_t row = rows_begin; row < rows_end; row++) {
        nk_i32_t spread;
        nk_i32_t const base = nk_mxfp8e5m2_base_sapphireamx_(scales, scales_stride, row, depth, &spread);
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = nk_mxfp8e5m2_sumsq_sapphireamx_(
            values, stride, scales, scales_stride, base, row, depth);
    }
    for (nk_size_t chunk_start = rows_begin; chunk_start < vector_count && rows_begin < rows_end; chunk_start += 256) {
        nk_size_t const chunk_end = nk_min_of_two(chunk_start + 256, vector_count);
        nk_i32_t column_spread_max = 0;
        for (nk_size_t column = chunk_start; column < chunk_end; column++) {
            nk_i32_t spread;
            nk_i32_t const base = nk_mxfp8e5m2_base_sapphireamx_(scales, scales_stride, column, depth, &spread);
            column_exponents[column - chunk_start] = base;
            column_spreads[column - chunk_start] = spread;
            column_spread_max = spread > column_spread_max ? spread : column_spread_max;
            column_norms[column - chunk_start] = nk_mxfp8e5m2_sumsq_sapphireamx_(values, stride, scales, scales_stride,
                                                                                 base, column, depth);
        }
        for (nk_size_t row = rows_begin; row < rows_end; row++) {
            nk_size_t const column_first = chunk_start > row + 1 ? chunk_start : row + 1;
            if (column_first >= chunk_end) continue;
            nk_f32_t *result_row = (nk_f32_t *)((nk_byte_t *)result + row * result_stride);
            nk_i32_t row_spread;
            nk_i32_t const row_base = nk_mxfp8e5m2_base_sapphireamx_(scales, scales_stride, row, depth, &row_spread);
            {
                nk_f32_t row_norm;
                nk_copy_bytes_(&row_norm, (nk_byte_t const *)result_row + row * sizeof(row_norm), sizeof(row_norm));
                nk_euclideans_scaled_finish_row_sapphireamx_(result_row + column_first, chunk_end - column_first, 1,
                                                             row_base, column_exponents + (column_first - chunk_start),
                                                             row_norm, column_norms + (column_first - chunk_start));
            }
            if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spread_max, 1,
                                                     nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k))
                continue;
            for (nk_size_t column = column_first; column < chunk_end; column++) {
                if (!nk_dots_scaled_exceeds_sapphireamx_(row_spread, column_spreads[column - chunk_start], 1,
                                                         nk_dots_spread_limit_mxfp8e5m2_sapphireamx_k))
                    continue;
                nk_cross_wide_sum_t row_sumsq, column_sumsq;
                nk_cross_wide_sum_t const dot = nk_cross_scaled_exact_wide_mxfp8e5m2_serial_(
                    (nk_u8_t const *)values + row * stride, (nk_u8_t const *)scales + row * scales_stride,
                    (nk_u8_t const *)values + column * stride, (nk_u8_t const *)scales + column * scales_stride, depth,
                    &row_sumsq, &column_sumsq);
                nk_f32_t const finished = nk_euclidean_from_wide_f32_serial_(dot, row_sumsq, column_sumsq);
                nk_copy_bytes_((nk_byte_t *)result_row + column * sizeof(finished), &finished, sizeof(finished));
            }
        }
    }
    for (nk_size_t row = rows_begin; row < rows_end; row++)
        ((nk_f32_t *)((nk_byte_t *)result + row * result_stride))[row] = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e2m3_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e2m3_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                        nk_size_t depth, nk_workspace_t *workspace,
                                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e2m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                         nk_size_t rows_begin, nk_size_t rows_end,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e2m3_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                           nk_size_t rows_begin, nk_size_t rows_end,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e2m3_sapphireamx( //
    nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e2m3_t);
    nk_status_t const status = nk_gemm_packed_e2m3_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_angulars_packed_finalize_e2m3_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e2m3_sapphireamx( //
    nk_e2m3_t const *a, void const *b_packed, nk_f32_t *c,     //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,        //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e2m3_t);
    nk_status_t const status = nk_gemm_packed_e2m3_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_euclideans_packed_finalize_e2m3_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e2m3_sapphireamx( //
    nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e2m3_t);
    nk_status_t const status = nk_gram_e2m3_sapphireamx_(vectors, vector_count, depth, stride, (nk_f32_t *)result,
                                                         result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_angulars_symmetric_finalize_e2m3_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                     result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e2m3_sapphireamx( //
    nk_e2m3_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e2m3_t);
    nk_status_t const status = nk_gram_e2m3_sapphireamx_(vectors, vector_count, depth, stride, (nk_f32_t *)result,
                                                         result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_euclideans_symmetric_finalize_e2m3_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                       result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e2m1_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e2m1_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                        nk_size_t depth, nk_workspace_t *workspace,
                                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e2m1_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                         nk_size_t rows_begin, nk_size_t rows_end,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e2m1_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                           nk_size_t rows_begin, nk_size_t rows_end,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e2m1_sapphireamx( //
    nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c, //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e2m1x2_t);
    nk_status_t const status = nk_gemm_packed_e2m1_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_angulars_packed_finalize_e2m1_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e2m1_sapphireamx( //
    nk_e2m1x2_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,        //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e2m1x2_t);
    nk_status_t const status = nk_gemm_packed_e2m1_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_euclideans_packed_finalize_e2m1_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e2m1_sapphireamx( //
    nk_e2m1x2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= nk_size_divide_round_up_(depth, 2) * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e2m1x2_t);
    nk_status_t const status = nk_gram_e2m1_sapphireamx_(vectors, vector_count, depth, stride, (nk_f32_t *)result,
                                                         result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_angulars_symmetric_finalize_e2m1_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                     result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e2m1_sapphireamx( //
    nk_e2m1x2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= nk_size_divide_round_up_(depth, 2) * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e2m1x2_t);
    nk_status_t const status = nk_gram_e2m1_sapphireamx_(vectors, vector_count, depth, stride, (nk_f32_t *)result,
                                                         result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_euclideans_symmetric_finalize_e2m1_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                       result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_workspace_e3m2_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                      nk_size_t depth, nk_workspace_t *workspace,
                                                                      nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_workspace_e3m2_sapphireamx(nk_size_t rows, nk_size_t columns,
                                                                        nk_size_t depth, nk_workspace_t *workspace,
                                                                        nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(rows), nk_unused_(columns), nk_unused_(depth), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_workspace_e3m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                         nk_size_t rows_begin, nk_size_t rows_end,
                                                                         nk_workspace_t *workspace,
                                                                         nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_workspace_e3m2_sapphireamx(nk_size_t vector_count, nk_size_t depth,
                                                                           nk_size_t rows_begin, nk_size_t rows_end,
                                                                           nk_workspace_t *workspace,
                                                                           nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(vector_count), nk_unused_(depth), nk_unused_(rows_begin), nk_unused_(rows_end), nk_unused_(stream);
    workspace->fastest_bytes = 0, workspace->smallest_bytes = 0, workspace->bytes_per_slot = 0;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_packed_e3m2_sapphireamx( //
    nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c,   //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,      //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e3m2_t);
    nk_status_t const status = nk_gemm_packed_e3m2_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_angulars_packed_finalize_e3m2_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_packed_e3m2_sapphireamx( //
    nk_e3m2_t const *a, void const *b_packed, nk_f32_t *c,     //
    nk_size_t rows, nk_size_t columns, nk_size_t depth,        //
    nk_size_t a_stride, nk_size_t c_stride, void *workspace, nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_size_t const a_stride_elements = a_stride / sizeof(nk_e3m2_t);
    nk_status_t const status = nk_gemm_packed_e3m2_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride,
                                                                c_stride);
    if (status != nk_success_k || depth == 0) return status;
    nk_euclideans_packed_finalize_e3m2_sapphireamx_(a, b_packed, c, rows, columns, depth, a_stride_elements, c_stride);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angulars_symmetric_e3m2_sapphireamx( //
    nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e3m2_t);
    nk_status_t const status = nk_gram_e3m2_sapphireamx_(vectors, vector_count, depth, stride, (nk_f32_t *)result,
                                                         result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_angulars_symmetric_finalize_e3m2_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                     result_stride, rows_begin, rows_end);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclideans_symmetric_e3m2_sapphireamx( //
    nk_e3m2_t const *vectors, nk_size_t vector_count, nk_size_t depth,
    nk_size_t stride, //
    nk_f32_t *result, nk_size_t result_stride, nk_size_t rows_begin, nk_size_t rows_end, void *workspace,
    nk_size_t workspace_bytes, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    nk_unused_(workspace), nk_unused_(workspace_bytes);
    nk_assert_(stream == NUMKONG_NULL);
    nk_assert_(stride % sizeof(*vectors) == 0 && stride >= depth * sizeof(*vectors));
    rows_end = nk_min_of_two(rows_end, vector_count);
    nk_size_t const stride_elements = stride / sizeof(nk_e3m2_t);
    nk_status_t const status = nk_gram_e3m2_sapphireamx_(vectors, vector_count, depth, stride, (nk_f32_t *)result,
                                                         result_stride, rows_begin, rows_end);
    if (status != nk_success_k) return status;
    nk_euclideans_symmetric_finalize_e3m2_sapphireamx_(vectors, vector_count, depth, stride_elements, result,
                                                       result_stride, rows_begin, rows_end);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIALS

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
#endif // NUMKONG_SPATIALS_SAPPHIREAMX_H
