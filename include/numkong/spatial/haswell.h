/**
 *  @file include/numkong/spatial/haswell.h
 *  @author Ash Vardanian
 *  @date March 14, 2023
 *  @brief SIMD-accelerated spatial similarity measures for Haswell.
 *
 *  @sa c/numkong/spatial.h
 *
 *  @section spatial_haswell_instructions Key AVX2 Spatial Instructions
 *
 *  @verbatim
 *  Intrinsic        Instruction             Haswell    Genoa
 *  _mm256_fmadd_ps  VFMADD (YMM, YMM, YMM)  5cy @ p01  4cy @ p01
 *  _mm256_mul_ps    VMULPS (YMM, YMM, YMM)  5cy @ p01  3cy @ p01
 *  _mm256_add_ps    VADDPS (YMM, YMM, YMM)  3cy @ p01  3cy @ p23
 *  _mm256_sub_ps    VSUBPS (YMM, YMM, YMM)  3cy @ p01  3cy @ p23
 *  _mm_rsqrt_ps     VRSQRTPS (XMM, XMM)     5cy @ p0   4cy @ p01
 *  _mm_sqrt_ps      VSQRTPS (XMM, XMM)      11cy @ p0  15cy @ p01
 *  _mm256_sqrt_ps   VSQRTPS (YMM, YMM)      19cy @ p0  15cy @ p01
 *  @endverbatim
 *
 *  For angular distance normalization, @c _mm_rsqrt_ps provides ~12-bit precision, 1.5 x 2⁻¹²
 *  error. Newton-Raphson refinement doubles precision to ~22-24 bits, sufficient for f32. For f64
 *  we use the exact @c _mm_sqrt_pd instruction since fast rsqrt approximations lack f64 precision.
 */
#ifndef NUMKONG_SPATIAL_HASWELL_H
#define NUMKONG_SPATIAL_HASWELL_H

#if NUMKONG_ARCH_X8664_
#if NUMKONG_ARCH_X8664_HASWELL_

#include "numkong/types.h"          // `nk_u32_t`
#include "numkong/cast/haswell.h"   // `nk_partial_load_f16x8_to_f32x8_haswell_`
#include "numkong/dot/haswell.h"    // `nk_dot_f32x4_state_haswell_t`
#include "numkong/reduce/haswell.h" // `nk_reduce_add_f32x8_haswell_`
#include "numkong/spatial/serial.h" // `nk_euclidean_rescan_f64_serial_`, `nk_euclidean_rescan_bf16_serial_`

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,f16c,fma,bmi,bmi2,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2", "f16c", "fma", "bmi", "bmi2", "popcnt")
#endif

/** Reciprocal square root of 4 floats with Newton-Raphson refinement, 0 for an infinite input. */
NUMKONG_INLINE __m128 nk_rsqrt_f32x4_haswell_(__m128 x) {
    // `_mm_rsqrt_ps` reads subnormals as 0, so they go in scaled by 2⁶⁴ and come out scaled by 2³²
    __m128 const subnormal_f32x4 = _mm_and_ps(_mm_cmplt_ps(x, _mm_set1_ps(0x1p-126f)),
                                              _mm_cmpgt_ps(x, _mm_setzero_ps()));
    __m128 const scaled_f32x4 = _mm_mul_ps(x, _mm_blendv_ps(_mm_set1_ps(1.0f), _mm_set1_ps(0x1p64f), subnormal_f32x4));
    __m128 rsqrt_f32x4 = _mm_rsqrt_ps(scaled_f32x4);
    __m128 nr_f32x4 = _mm_mul_ps(_mm_mul_ps(scaled_f32x4, rsqrt_f32x4), rsqrt_f32x4);
    nr_f32x4 = _mm_sub_ps(_mm_set1_ps(3.0f), nr_f32x4);
    // The Newton step turns the estimate of 0 for an infinite input into ∞ × 0 = NaN
    __m128 const finite_f32x4 = _mm_cmpneq_ps(x, _mm_set1_ps(NUMKONG_F32_INF));
    __m128 const root_f32x4 = _mm_and_ps(finite_f32x4,
                                         _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(0.5f), rsqrt_f32x4), nr_f32x4));
    return _mm_mul_ps(root_f32x4, _mm_blendv_ps(_mm_set1_ps(1.0f), _mm_set1_ps(0x1p32f), subnormal_f32x4));
}

/** Square root of 4 floats, clamping negatives from rounding to zero and keeping NaN. */
NUMKONG_INLINE __m128 nk_sqrt_f32x4_haswell_(__m128 x) { return _mm_sqrt_ps(_mm_max_ps(_mm_setzero_ps(), x)); }

/** Angular from_dot: computes 1 − dot × rsqrt(q) × rsqrt(t) for 4 pairs, where q is @p query_sumsq
 *  and t each target's sum of squares, with the rules of the serial variant. Separate reciprocal
 *  square roots avoid overflowing the product of two finite-but-large norms. */
NUMKONG_INLINE void nk_angular_through_f32_from_dot_haswell_(nk_b128_vec_t const *dots_vec, nk_f32_t query_sumsq,
                                                             nk_b128_vec_t const *target_sumsqs_vec,
                                                             nk_b128_vec_t *result_vec) {
    __m128 const zeros_f32x4 = _mm_setzero_ps(), ones_f32x4 = _mm_set1_ps(1.0f), dots_f32x4 = dots_vec->xmm_ps;
    __m128 const query_sumsq_f32x4 = _mm_set1_ps(query_sumsq), target_sumsqs_f32x4 = target_sumsqs_vec->xmm_ps;
    __m128 const rsqrt_f32x4 = _mm_mul_ps(nk_rsqrt_f32x4_haswell_(query_sumsq_f32x4),
                                          nk_rsqrt_f32x4_haswell_(target_sumsqs_f32x4));
    __m128 angular_f32x4 = _mm_max_ps(zeros_f32x4, _mm_sub_ps(ones_f32x4, _mm_mul_ps(dots_f32x4, rsqrt_f32x4)));
    __m128 const unit_f32x4 = _mm_or_ps(
        _mm_cmpeq_ps(dots_f32x4, zeros_f32x4),
        _mm_or_ps(_mm_cmpeq_ps(query_sumsq_f32x4, zeros_f32x4), _mm_cmpeq_ps(target_sumsqs_f32x4, zeros_f32x4)));
    angular_f32x4 = _mm_blendv_ps(angular_f32x4, ones_f32x4, unit_f32x4);
    angular_f32x4 = _mm_andnot_ps(_mm_cmpeq_ps(_mm_add_ps(query_sumsq_f32x4, target_sumsqs_f32x4), zeros_f32x4),
                                  angular_f32x4);
    // A NaN dot outranks the zero-norm cases
    result_vec->xmm_ps = _mm_blendv_ps(angular_f32x4, dots_f32x4, _mm_cmpunord_ps(dots_f32x4, dots_f32x4));
}

/** Euclidean from_dot: computes √(q + t − 2 × dot) for 4 pairs, where q is @p query_sumsq and t
 *  each target's sum of squares. */
NUMKONG_INLINE void nk_euclidean_through_f32_from_dot_haswell_(nk_b128_vec_t const *dots_vec, nk_f32_t query_sumsq,
                                                               nk_b128_vec_t const *target_sumsqs_vec,
                                                               nk_b128_vec_t *result_vec) {
    __m128 dots_f32x4 = dots_vec->xmm_ps;
    __m128 query_sumsq_f32x4 = _mm_set1_ps(query_sumsq);
    __m128 sum_sq_f32x4 = _mm_add_ps(query_sumsq_f32x4, target_sumsqs_vec->xmm_ps);
    __m128 dist_sq_f32x4 = _mm_fnmadd_ps(_mm_set1_ps(2.0f), dots_f32x4, sum_sq_f32x4);
    result_vec->xmm_ps = nk_sqrt_f32x4_haswell_(dist_sq_f32x4);
}

/** Angular from_dot for native f64: 1 − dot / (√q × √t) for 4 pairs, where q is @p query_sumsq and
 *  t each target's sum of squares, with the rules of the serial variant. Separate square roots
 *  avoid overflowing the product of two finite-but-large norms. */
NUMKONG_INLINE void nk_angular_through_f64_from_dot_haswell_(nk_b256_vec_t const *dots_vec, nk_f64_t query_sumsq,
                                                             nk_b256_vec_t const *target_sumsqs_vec,
                                                             nk_b256_vec_t *result_vec) {
    __m256d const zeros_f64x4 = _mm256_setzero_pd(), ones_f64x4 = _mm256_set1_pd(1.0), dots_f64x4 = dots_vec->ymm_pd;
    __m256d const query_sumsq_f64x4 = _mm256_set1_pd(query_sumsq), target_sumsqs_f64x4 = target_sumsqs_vec->ymm_pd;
    __m256d const norm_f64x4 = _mm256_mul_pd(_mm256_sqrt_pd(query_sumsq_f64x4), _mm256_sqrt_pd(target_sumsqs_f64x4));
    __m256d angular_f64x4 = _mm256_max_pd(zeros_f64x4,
                                          _mm256_sub_pd(ones_f64x4, _mm256_div_pd(dots_f64x4, norm_f64x4)));
    __m256d const unit_f64x4 = _mm256_or_pd(_mm256_cmp_pd(dots_f64x4, zeros_f64x4, _CMP_EQ_OQ),
                                            _mm256_or_pd(_mm256_cmp_pd(query_sumsq_f64x4, zeros_f64x4, _CMP_EQ_OQ),
                                                         _mm256_cmp_pd(target_sumsqs_f64x4, zeros_f64x4, _CMP_EQ_OQ)));
    angular_f64x4 = _mm256_blendv_pd(angular_f64x4, ones_f64x4, unit_f64x4);
    angular_f64x4 = _mm256_andnot_pd(
        _mm256_cmp_pd(_mm256_add_pd(query_sumsq_f64x4, target_sumsqs_f64x4), zeros_f64x4, _CMP_EQ_OQ), angular_f64x4);
    // A NaN dot outranks the zero-norm cases
    result_vec->ymm_pd = _mm256_blendv_pd(angular_f64x4, dots_f64x4,
                                          _mm256_cmp_pd(dots_f64x4, dots_f64x4, _CMP_UNORD_Q));
}

/** Euclidean from_dot for native f64: √(q + t − 2 × dot) for 4 pairs, where q is @p query_sumsq and
 *  t each target's sum of squares. */
NUMKONG_INLINE void nk_euclidean_through_f64_from_dot_haswell_(nk_b256_vec_t const *dots_vec, nk_f64_t query_sumsq,
                                                               nk_b256_vec_t const *target_sumsqs_vec,
                                                               nk_b256_vec_t *result_vec) {
    __m256d dots_f64x4 = dots_vec->ymm_pd;
    __m256d query_sumsq_f64x4 = _mm256_set1_pd(query_sumsq);
    __m256d sum_sq_f64x4 = _mm256_add_pd(query_sumsq_f64x4, target_sumsqs_vec->ymm_pd);
    __m256d dist_sq_f64x4 = _mm256_fnmadd_pd(_mm256_set1_pd(2.0), dots_f64x4, sum_sq_f64x4);
    // MAXPD returns its second operand when either is NaN
    result_vec->ymm_pd = _mm256_sqrt_pd(_mm256_max_pd(_mm256_setzero_pd(), dist_sq_f64x4));
}

/** Rounds 8 u64 lanes, 4 in each argument, into f32 within 2 roundings below 2⁶³, @p first_u64x4
 *  into the low half: each 32-bit word converts below bit 31 and adds bit 31 back, and the high
 *  word joins the low one in one FMA. */
NUMKONG_INLINE __m256 nk_u64x4x2_to_f32x8_haswell_(__m256i first_u64x4, __m256i second_u64x4) {
    __m256i const below_bit_31_u32x8 = _mm256_set1_epi32(0x7FFFFFFF);
    __m256 const bit_31_f32x8 = _mm256_set1_ps(2147483648.0f);
    // In-lane shuffles order the words as lanes 0 1 of each argument, then lanes 2 3
    __m256 const first_f32x8 = _mm256_castsi256_ps(first_u64x4), second_f32x8 = _mm256_castsi256_ps(second_u64x4);
    __m256i const high_words_u32x8 = _mm256_castps_si256(
        _mm256_shuffle_ps(first_f32x8, second_f32x8, _MM_SHUFFLE(3, 1, 3, 1)));
    __m256i const low_words_u32x8 = _mm256_castps_si256(
        _mm256_shuffle_ps(first_f32x8, second_f32x8, _MM_SHUFFLE(2, 0, 2, 0)));
    __m256 const high_f32x8 = _mm256_add_ps(
        _mm256_cvtepi32_ps(_mm256_and_si256(high_words_u32x8, below_bit_31_u32x8)),
        _mm256_and_ps(_mm256_castsi256_ps(_mm256_srai_epi32(high_words_u32x8, 31)), bit_31_f32x8));
    __m256 const low_f32x8 = _mm256_add_ps(
        _mm256_cvtepi32_ps(_mm256_and_si256(low_words_u32x8, below_bit_31_u32x8)),
        _mm256_and_ps(_mm256_castsi256_ps(_mm256_srai_epi32(low_words_u32x8, 31)), bit_31_f32x8));
    __m256 const values_f32x8 = _mm256_fmadd_ps(high_f32x8, _mm256_set1_ps(4294967296.0f), low_f32x8);
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(values_f32x8), _MM_SHUFFLE(3, 1, 2, 0)));
}

/** Rounds 4 i64 lanes within ±2⁴⁸ into f32 once, as the exact halves above and below bit 24. */
NUMKONG_INLINE __m128 nk_i64x4_to_f32x4_haswell_(__m256i values_i64x4) {
    __m256i const order_i32x8 = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    // Within ±2⁴⁸ the low word of a logical shift equals the arithmetic one
    __m128i const high_i32x4 = _mm256_castsi256_si128(
        _mm256_permutevar8x32_epi32(_mm256_srli_epi64(values_i64x4, 24), order_i32x8));
    __m128i const low_i32x4 = _mm256_castsi256_si128(
        _mm256_permutevar8x32_epi32(_mm256_and_si256(values_i64x4, _mm256_set1_epi64x(0xFFFFFF)), order_i32x8));
    return _mm_fmadd_ps(_mm_cvtepi32_ps(high_i32x4), _mm_set1_ps(16777216.0f), _mm_cvtepi32_ps(low_i32x4));
}

/** Angular from i32 dots: ab and d² are exact in u64 lanes, and their gap and ab round into f32. */
NUMKONG_INLINE void nk_angular_through_i32_from_dot_haswell_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                             nk_b128_vec_t const *target_sumsqs_vec,
                                                             nk_b128_vec_t *result_vec) {
    __m128i const dots_i32x4 = dots_vec->xmm, target_sumsqs_u32x4 = target_sumsqs_vec->xmm;
    __m128i const query_sumsq_u32x4 = _mm_set1_epi32((nk_i32_t)query_sumsq), zeros_i32x4 = _mm_setzero_si128();
    __m256i const products_u64x4 = _mm256_mul_epu32(_mm256_cvtepu32_epi64(target_sumsqs_u32x4),
                                                    _mm256_set1_epi64x(query_sumsq));
    __m256i const dots_i64x4 = _mm256_cvtepi32_epi64(dots_i32x4);
    __m256i const gaps_u64x4 = _mm256_sub_epi64(products_u64x4, _mm256_mul_epi32(dots_i64x4, dots_i64x4));
    __m256 const products_gaps_f32x8 = nk_u64x4x2_to_f32x8_haswell_(products_u64x4, gaps_u64x4);
    __m128 const products_f32x4 = _mm256_castps256_ps128(products_gaps_f32x8);
    __m128 const gaps_f32x4 = _mm256_extractf128_ps(products_gaps_f32x8, 1);
    __m128 const dots_f32x4 = _mm_cvtepi32_ps(dots_i32x4), norms_f32x4 = _mm_sqrt_ps(products_f32x4);
    // A positive d gives (ab − d²) / (ab + d · s), the rest (s − d) / s, neither cancelling
    __m128 const positive_f32x4 = _mm_castsi128_ps(_mm_cmpgt_epi32(dots_i32x4, zeros_i32x4));
    __m128 const numerators_f32x4 = _mm_blendv_ps(_mm_sub_ps(norms_f32x4, dots_f32x4), gaps_f32x4, positive_f32x4);
    __m128 const denominators_f32x4 = _mm_blendv_ps(norms_f32x4, _mm_fmadd_ps(dots_f32x4, norms_f32x4, products_f32x4),
                                                    positive_f32x4);
    __m128 angular_f32x4 = _mm_max_ps(_mm_div_ps(numerators_f32x4, denominators_f32x4), _mm_setzero_ps());
    __m128i const unit_i32x4 = _mm_or_si128(
        _mm_cmpeq_epi32(dots_i32x4, zeros_i32x4),
        _mm_cmpeq_epi32(_mm_min_epu32(query_sumsq_u32x4, target_sumsqs_u32x4), zeros_i32x4));
    __m128i const empty_i32x4 = _mm_cmpeq_epi32(_mm_or_si128(query_sumsq_u32x4, target_sumsqs_u32x4), zeros_i32x4);
    angular_f32x4 = _mm_blendv_ps(angular_f32x4, _mm_set1_ps(1.0f), _mm_castsi128_ps(unit_i32x4));
    result_vec->xmm_ps = _mm_andnot_ps(_mm_castsi128_ps(empty_i32x4), angular_f32x4);
}

/** Euclidean from i32 dots: a + b − 2d is exact in i64 lanes and rounds once into f32. */
NUMKONG_INLINE void nk_euclidean_through_i32_from_dot_haswell_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                               nk_b128_vec_t const *target_sumsqs_vec,
                                                               nk_b128_vec_t *result_vec) {
    __m256i const sums_i64x4 = _mm256_add_epi64(_mm256_set1_epi64x(query_sumsq),
                                                _mm256_cvtepu32_epi64(target_sumsqs_vec->xmm));
    __m256i const dist_sq_i64x4 = _mm256_sub_epi64(sums_i64x4,
                                                   _mm256_slli_epi64(_mm256_cvtepi32_epi64(dots_vec->xmm), 1));
    result_vec->xmm_ps = nk_sqrt_f32x4_haswell_(nk_i64x4_to_f32x4_haswell_(dist_sq_i64x4));
}

/** Angular from u32 dots: ab and d² are exact in u64 lanes, and their gap and ab round into f32. */
NUMKONG_INLINE void nk_angular_through_u32_from_dot_haswell_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                             nk_b128_vec_t const *target_sumsqs_vec,
                                                             nk_b128_vec_t *result_vec) {
    __m128i const dots_u32x4 = dots_vec->xmm, target_sumsqs_u32x4 = target_sumsqs_vec->xmm;
    __m128i const query_sumsq_u32x4 = _mm_set1_epi32((nk_i32_t)query_sumsq), zeros_i32x4 = _mm_setzero_si128();
    __m256i const products_u64x4 = _mm256_mul_epu32(_mm256_cvtepu32_epi64(target_sumsqs_u32x4),
                                                    _mm256_set1_epi64x(query_sumsq));
    __m256i const dots_u64x4 = _mm256_cvtepu32_epi64(dots_u32x4);
    __m256i const gaps_u64x4 = _mm256_sub_epi64(products_u64x4, _mm256_mul_epu32(dots_u64x4, dots_u64x4));
    __m256 const products_gaps_f32x8 = nk_u64x4x2_to_f32x8_haswell_(products_u64x4, gaps_u64x4);
    __m128 const products_f32x4 = _mm256_castps256_ps128(products_gaps_f32x8);
    __m128 const gaps_f32x4 = _mm256_extractf128_ps(products_gaps_f32x8, 1);
    // Halves below 2¹⁶ convert exactly, and the one FMA rounds the u32 dot once
    __m128 const dots_f32x4 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_srli_epi32(dots_u32x4, 16)), _mm_set1_ps(65536.0f),
                                           _mm_cvtepi32_ps(_mm_and_si128(dots_u32x4, _mm_set1_epi32(0xFFFF))));
    __m128 const norms_f32x4 = _mm_sqrt_ps(products_f32x4);
    // (ab − d²) / (ab + d · s) never cancels for a non-negative d, and the rules cover d = 0
    __m128 const denominators_f32x4 = _mm_fmadd_ps(dots_f32x4, norms_f32x4, products_f32x4);
    __m128 angular_f32x4 = _mm_max_ps(_mm_div_ps(gaps_f32x4, denominators_f32x4), _mm_setzero_ps());
    __m128i const unit_i32x4 = _mm_or_si128(
        _mm_cmpeq_epi32(dots_u32x4, zeros_i32x4),
        _mm_cmpeq_epi32(_mm_min_epu32(query_sumsq_u32x4, target_sumsqs_u32x4), zeros_i32x4));
    __m128i const empty_i32x4 = _mm_cmpeq_epi32(_mm_or_si128(query_sumsq_u32x4, target_sumsqs_u32x4), zeros_i32x4);
    angular_f32x4 = _mm_blendv_ps(angular_f32x4, _mm_set1_ps(1.0f), _mm_castsi128_ps(unit_i32x4));
    result_vec->xmm_ps = _mm_andnot_ps(_mm_castsi128_ps(empty_i32x4), angular_f32x4);
}

/** Euclidean from u32 dots: a + b − 2d is exact in i64 lanes and rounds once into f32. */
NUMKONG_INLINE void nk_euclidean_through_u32_from_dot_haswell_(nk_b128_vec_t const *dots_vec, nk_u32_t query_sumsq,
                                                               nk_b128_vec_t const *target_sumsqs_vec,
                                                               nk_b128_vec_t *result_vec) {
    __m256i const sums_i64x4 = _mm256_add_epi64(_mm256_set1_epi64x(query_sumsq),
                                                _mm256_cvtepu32_epi64(target_sumsqs_vec->xmm));
    __m256i const dist_sq_i64x4 = _mm256_sub_epi64(sums_i64x4,
                                                   _mm256_slli_epi64(_mm256_cvtepu32_epi64(dots_vec->xmm), 1));
    result_vec->xmm_ps = nk_sqrt_f32x4_haswell_(nk_i64x4_to_f32x4_haswell_(dist_sq_i64x4));
}

NUMKONG_INLINE nk_f64_t nk_angular_normalize_f64_haswell_(nk_f64_t ab, nk_f64_t a2, nk_f64_t b2) {

    // If both vectors have magnitude 0, the distance is 0.
    if (a2 == 0 && b2 == 0) return 0;
    // If any one of the vectors is 0, the square root of the product is 0,
    // the division is illformed, and the result is 1.
    else if (ab == 0) return 1;

    // Design note: We use exact `_mm_sqrt_pd` instead of fast rsqrt approximation.
    // The f32 `_mm_rsqrt_ps` has max relative error of 1.5 × 2⁻¹² (~11 bits precision).
    // Even with Newton-Raphson refinement (doubles precision to ~22-24 bits), this is
    // insufficient for f64's 52-bit mantissa, causing ULP errors in the hundreds of millions.
    // The `_mm_sqrt_pd` instruction has ~13 cycle latency but provides full f64 precision.
    // https://web.archive.org/web/20210208132927/http://assemblyrequired.crashworks.org/timing-square-root/
    __m128d squares_f64x2 = _mm_set_pd(a2, b2);
    __m128d sqrts_f64x2 = _mm_sqrt_pd(squares_f64x2);
    nk_f64_t a_sqrt = _mm_cvtsd_f64(_mm_unpackhi_pd(sqrts_f64x2, sqrts_f64x2));
    nk_f64_t b_sqrt = _mm_cvtsd_f64(sqrts_f64x2);
    nk_f64_t result = 1 - ab / (a_sqrt * b_sqrt);
    return result < 0 ? 0 : result;
}

NUMKONG_INLINE nk_f32_t nk_angular_normalize_f32_haswell_(nk_f32_t ab, nk_f32_t a2, nk_f32_t b2) {

    // If both vectors have magnitude 0, the distance is 0.
    if (a2 == 0.0f && b2 == 0.0f) return 0.0f;
    // If any one of the vectors is 0, the square root of the product is 0,
    // the division is illformed, and the result is 1.
    else if (ab == 0.0f) return 1.0f;

    // Load the squares into an __m128 register for single-precision floating-point operations
    __m128 squares_f32x4 = _mm_set_ps(a2, b2, a2, b2); // We replicate to make use of full register

    // Compute the reciprocal square root of the squares using `_mm_rsqrt_ps` (single-precision)
    __m128 rsqrts_f32x4 = _mm_rsqrt_ps(squares_f32x4);

    // Perform one iteration of Newton-Raphson refinement to improve the precision of rsqrt:
    // Formula: y' = y × (1.5 - 0.5 × x × y × y)
    __m128 half_f32x4 = _mm_set1_ps(0.5f);
    __m128 three_halves_f32x4 = _mm_set1_ps(1.5f);
    rsqrts_f32x4 = _mm_mul_ps(
        rsqrts_f32x4,
        _mm_sub_ps(three_halves_f32x4,
                   _mm_mul_ps(half_f32x4, _mm_mul_ps(squares_f32x4, _mm_mul_ps(rsqrts_f32x4, rsqrts_f32x4)))));

    // Extract the reciprocal square roots of a2 and b2 from the __m128 register
    nk_f32_t a2_reciprocal = _mm_cvtss_f32(_mm_shuffle_ps(rsqrts_f32x4, rsqrts_f32x4, _MM_SHUFFLE(0, 0, 0, 1)));
    nk_f32_t b2_reciprocal = _mm_cvtss_f32(rsqrts_f32x4);

    // Calculate the angular distance: 1 - dot_product × a2_reciprocal × b2_reciprocal
    nk_f32_t result = 1.0f - ab * a2_reciprocal * b2_reciprocal;
    return result < 0 ? 0 : result;
}

#pragma region F16 and BF16 Floats

/** Squared Euclidean distance between two f16 vectors, accumulated in f32. */
NUMKONG_INLINE void nk_squared_distance_f16_haswell_(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n,
                                                     nk_f32_t *result) {
    __m256 a_f32x8, b_f32x8;
    __m256 distance_sq_f32x8 = _mm256_setzero_ps();

nk_sqeuclidean_f16_haswell_cycle:
    if (n < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_f16x8_to_f32x8_haswell_(a, &a_vec, n);
        nk_partial_load_f16x8_to_f32x8_haswell_(b, &b_vec, n);
        a_f32x8 = a_vec.ymm_ps;
        b_f32x8 = b_vec.ymm_ps;
        n = 0;
    }
    else {
        a_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)a));
        b_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)b));
        n -= 8, a += 8, b += 8;
    }
    __m256 diff_f32x8 = _mm256_sub_ps(a_f32x8, b_f32x8);
    distance_sq_f32x8 = _mm256_fmadd_ps(diff_f32x8, diff_f32x8, distance_sq_f32x8);
    if (n) goto nk_sqeuclidean_f16_haswell_cycle;

    *result = nk_reduce_add_f32x8_haswell_(distance_sq_f32x8);
}

/** Squared Euclidean distance between two bf16 vectors, accumulated in f32. */
NUMKONG_INLINE void nk_squared_distance_bf16_haswell_(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                      nk_f32_t *result) {
    __m256i a_bf16_i16x16, b_bf16_i16x16;
    __m256 distance_sq_f32x8 = _mm256_setzero_ps();
    __m256i mask_high_u32x8 = _mm256_set1_epi32((int)0xFFFF0000);

nk_sqeuclidean_bf16_haswell_cycle:
    if (n < 16) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b16x16_haswell_(a, &a_vec, n);
        nk_partial_load_b16x16_haswell_(b, &b_vec, n);
        a_bf16_i16x16 = a_vec.ymm;
        b_bf16_i16x16 = b_vec.ymm;
        n = 0;
    }
    else {
        a_bf16_i16x16 = _mm256_loadu_si256((__m256i const *)a);
        b_bf16_i16x16 = _mm256_loadu_si256((__m256i const *)b);
        n -= 16, a += 16, b += 16;
    }
    __m256 a_even_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(a_bf16_i16x16, 16));
    __m256 b_even_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(b_bf16_i16x16, 16));
    __m256 diff_even_f32x8 = _mm256_sub_ps(a_even_f32x8, b_even_f32x8);
    distance_sq_f32x8 = _mm256_fmadd_ps(diff_even_f32x8, diff_even_f32x8, distance_sq_f32x8);
    __m256 a_odd_f32x8 = _mm256_castsi256_ps(_mm256_and_si256(a_bf16_i16x16, mask_high_u32x8));
    __m256 b_odd_f32x8 = _mm256_castsi256_ps(_mm256_and_si256(b_bf16_i16x16, mask_high_u32x8));
    __m256 diff_odd_f32x8 = _mm256_sub_ps(a_odd_f32x8, b_odd_f32x8);
    distance_sq_f32x8 = _mm256_fmadd_ps(diff_odd_f32x8, diff_odd_f32x8, distance_sq_f32x8);
    if (n) goto nk_sqeuclidean_bf16_haswell_cycle;

    *result = nk_reduce_add_f32x8_haswell_(distance_sq_f32x8);
}

#pragma endregion F16 and BF16 Floats

#pragma region I8 and U8 Integers

/** Squared Euclidean distance between two i8 vectors, accumulated in i32. */
NUMKONG_INLINE void nk_squared_distance_i8_haswell_(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *result) {
    // Optimized i8 L2-squared using saturating subtract + VPMADDWD
    //
    // Approach:
    //   - XOR with 0x80 to reinterpret signed i8 as unsigned u8
    //   - Compute |a-b| using unsigned saturating subtraction: diff = (a ⊖ b) | (b ⊖ a)
    //   - Zero-extend u8→u16 using unpacking (1cy latency @ p5)
    //   - Square using vpmaddwd on u16 values (32 elements/iteration)
    //
    // The XOR bias is needed because subs_epu8 (unsigned) saturates to 0 when the result
    // would be negative, so OR-ing both directions gives the true |a-b|.
    // A naive subs_epi8 (signed) would saturate to -128, corrupting the OR trick.
    //
    // Correctness: For squared distance, |a-b|² = (a-b)², so unsigned absolute differences are valid.
    //              The XOR preserves distances: |a-b| = |(a^0x80) - (b^0x80)|.
    //
    __m256i distance_sq_low_i32x8 = _mm256_setzero_si256();
    __m256i distance_sq_high_i32x8 = _mm256_setzero_si256();
    __m256i const zeros_i8x32 = _mm256_setzero_si256();
    __m256i const bias_i8x32 = _mm256_set1_epi8((char)0x80);
    __m256i diff_low_i16x16, diff_high_i16x16;
    __m256i a_i8x32, b_i8x32, diff_u8x32;

    // Process 32 elements per iteration with 256-bit loads

nk_sqeuclidean_i8_haswell_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a, &a_vec, n);
        nk_partial_load_b8x32_haswell_(b, &b_vec, n);
        a_i8x32 = a_vec.ymm;
        b_i8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_i8x32 = _mm256_loadu_si256((__m256i const *)a);
        b_i8x32 = _mm256_loadu_si256((__m256i const *)b);
        a += 32, b += 32, n -= 32;
    }

    // Reinterpret signed i8 as unsigned u8 by flipping the sign bit
    a_i8x32 = _mm256_xor_si256(a_i8x32, bias_i8x32);
    b_i8x32 = _mm256_xor_si256(b_i8x32, bias_i8x32);

    // Unsigned saturating subtraction clamps each direction to 0 where it would be negative, so
    // OR-ing both directions gives the absolute difference as unsigned
    diff_u8x32 = _mm256_or_si256(_mm256_subs_epu8(a_i8x32, b_i8x32), _mm256_subs_epu8(b_i8x32, a_i8x32));

    // Zero-extend to i16 using unpack (1cy @ p5, much faster than cvtepi8_epi16)
    diff_low_i16x16 = _mm256_unpacklo_epi8(diff_u8x32, zeros_i8x32);
    diff_high_i16x16 = _mm256_unpackhi_epi8(diff_u8x32, zeros_i8x32);

    // Multiply and accumulate at i16 level, accumulate at i32 level
    distance_sq_low_i32x8 = _mm256_add_epi32(distance_sq_low_i32x8,
                                             _mm256_madd_epi16(diff_low_i16x16, diff_low_i16x16));
    distance_sq_high_i32x8 = _mm256_add_epi32(distance_sq_high_i32x8,
                                              _mm256_madd_epi16(diff_high_i16x16, diff_high_i16x16));

    if (n) goto nk_sqeuclidean_i8_haswell_cycle;

    // Reduce to scalar
    nk_u32_t distance_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(
        _mm256_add_epi32(distance_sq_low_i32x8, distance_sq_high_i32x8));

    *result = distance_sq_u32;
}

/** Squared Euclidean distance between two u8 vectors, accumulated in i32. */
NUMKONG_INLINE void nk_squared_distance_u8_haswell_(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result) {
    __m256i distance_sq_low_i32x8 = _mm256_setzero_si256();
    __m256i distance_sq_high_i32x8 = _mm256_setzero_si256();
    __m256i const zeros_i8x32 = _mm256_setzero_si256();

    __m256i a_u8x32, b_u8x32;

nk_sqeuclidean_u8_haswell_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a, &a_vec, n);
        nk_partial_load_b8x32_haswell_(b, &b_vec, n);
        a_u8x32 = a_vec.ymm;
        b_u8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_u8x32 = _mm256_loadu_si256((__m256i const *)a);
        b_u8x32 = _mm256_loadu_si256((__m256i const *)b);
        a += 32, b += 32, n -= 32;
    }

    // Subtracting unsigned vectors in AVX2 is done by saturating subtraction:
    __m256i diff_u8x32 = _mm256_or_si256(_mm256_subs_epu8(a_u8x32, b_u8x32), _mm256_subs_epu8(b_u8x32, a_u8x32));

    // Upcast `uint8` to `int16`. Unlike the signed version, we can use the unpacking
    // instructions instead of extracts, as they are much faster and more efficient.
    __m256i diff_low_i16x16 = _mm256_unpacklo_epi8(diff_u8x32, zeros_i8x32);
    __m256i diff_high_i16x16 = _mm256_unpackhi_epi8(diff_u8x32, zeros_i8x32);

    // Multiply and accumulate at `int16` level, accumulate at `int32` level:
    distance_sq_low_i32x8 = _mm256_add_epi32(distance_sq_low_i32x8,
                                             _mm256_madd_epi16(diff_low_i16x16, diff_low_i16x16));
    distance_sq_high_i32x8 = _mm256_add_epi32(distance_sq_high_i32x8,
                                              _mm256_madd_epi16(diff_high_i16x16, diff_high_i16x16));

    if (n) goto nk_sqeuclidean_u8_haswell_cycle;

    // Accumulate the 32-bit integers from `distance_sq_high_i32x8` and `distance_sq_low_i32x8`
    nk_u32_t distance_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(
        _mm256_add_epi32(distance_sq_low_i32x8, distance_sq_high_i32x8));

    *result = distance_sq_u32;
}

#pragma endregion I8 and U8 Integers

#pragma region F32 and F64 Floats

/** Squared Euclidean distance between two f64 vectors, summed in Dot2. */
NUMKONG_INLINE void nk_squared_distance_f64_haswell_(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n,
                                                     nk_f64_t *result) {
    __m256d sum_f64x4 = _mm256_setzero_pd(), compensation_f64x4 = _mm256_setzero_pd();
    __m256d a_f64x4, b_f64x4;

nk_sqeuclidean_f64_haswell_cycle:
    if (n < 4) {
        nk_b256_vec_t a_tail, b_tail;
        nk_partial_load_b64x4_haswell_(a, &a_tail, n);
        nk_partial_load_b64x4_haswell_(b, &b_tail, n);
        a_f64x4 = a_tail.ymm_pd;
        b_f64x4 = b_tail.ymm_pd;
        n = 0;
    }
    else {
        a_f64x4 = _mm256_loadu_pd(a);
        b_f64x4 = _mm256_loadu_pd(b);
        a += 4, b += 4, n -= 4;
    }
    __m256d diff_f64x4 = _mm256_sub_pd(a_f64x4, b_f64x4);
    nk_dot2_f64x4_haswell_(&sum_f64x4, &compensation_f64x4, diff_f64x4, diff_f64x4);
    if (n) goto nk_sqeuclidean_f64_haswell_cycle;

    *result = nk_dot_stable_sum_f64x4_haswell_(sum_f64x4, compensation_f64x4);
}

#pragma endregion F32 and F64 Floats

#pragma region FP8 Floats

/** Squared Euclidean distance between two e2m3 vectors, accumulated in f32. */
NUMKONG_INLINE void nk_squared_distance_e2m3_haswell_(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                      nk_f32_t *result) {
    __m256 distance_sq_f32x8 = _mm256_setzero_ps();

nk_sqeuclidean_e2m3_haswell_cycle:
    if (n < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        __m256 a_f32x8 = nk_e2m3x8_to_f32x8_haswell_(a_vec.xmm);
        __m256 b_f32x8 = nk_e2m3x8_to_f32x8_haswell_(b_vec.xmm);
        __m256 diff_f32x8 = _mm256_sub_ps(a_f32x8, b_f32x8);
        distance_sq_f32x8 = _mm256_fmadd_ps(diff_f32x8, diff_f32x8, distance_sq_f32x8);
    }
    else {
        __m256 a_f32x8 = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)a));
        __m256 b_f32x8 = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)b));
        __m256 diff_f32x8 = _mm256_sub_ps(a_f32x8, b_f32x8);
        distance_sq_f32x8 = _mm256_fmadd_ps(diff_f32x8, diff_f32x8, distance_sq_f32x8);
        n -= 8, a += 8, b += 8;
        goto nk_sqeuclidean_e2m3_haswell_cycle;
    }

    *result = nk_reduce_add_f32x8_haswell_(distance_sq_f32x8);
}

/** Squared Euclidean distance between two e3m2 vectors, accumulated in f32. */
NUMKONG_INLINE void nk_squared_distance_e3m2_haswell_(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                      nk_f32_t *result) {
    __m256 distance_sq_f32x8 = _mm256_setzero_ps();

nk_sqeuclidean_e3m2_haswell_cycle:
    if (n < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        __m256 a_f32x8 = nk_e3m2x8_to_f32x8_haswell_(a_vec.xmm);
        __m256 b_f32x8 = nk_e3m2x8_to_f32x8_haswell_(b_vec.xmm);
        __m256 diff_f32x8 = _mm256_sub_ps(a_f32x8, b_f32x8);
        distance_sq_f32x8 = _mm256_fmadd_ps(diff_f32x8, diff_f32x8, distance_sq_f32x8);
    }
    else {
        __m256 a_f32x8 = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)a));
        __m256 b_f32x8 = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)b));
        __m256 diff_f32x8 = _mm256_sub_ps(a_f32x8, b_f32x8);
        distance_sq_f32x8 = _mm256_fmadd_ps(diff_f32x8, diff_f32x8, distance_sq_f32x8);
        n -= 8, a += 8, b += 8;
        goto nk_sqeuclidean_e3m2_haswell_cycle;
    }

    *result = nk_reduce_add_f32x8_haswell_(distance_sq_f32x8);
}

/** Squared Euclidean distance between two e4m3 vectors, accumulated in f32. */
NUMKONG_INLINE void nk_squared_distance_e4m3_haswell_(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                      nk_f32_t *result) {
    // Two F32 accumulators break the dependency chain across the converted E4M3 halves.
    __m256 first_acc_f32x8 = _mm256_setzero_ps();
    __m256 second_acc_f32x8 = _mm256_setzero_ps();
    __m128i a_u8x16, b_u8x16;

nk_sqeuclidean_e4m3_haswell_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        a_u8x16 = a_vec.xmm;
        b_u8x16 = b_vec.xmm;
        n = 0;
    }
    else {
        a_u8x16 = _mm_loadu_si128((__m128i const *)a);
        b_u8x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }
    __m256 a_low_f32x8 = nk_e4m3x8_to_f32x8_haswell_(a_u8x16);
    __m256 a_high_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_unpackhi_epi64(a_u8x16, a_u8x16));
    __m256 b_low_f32x8 = nk_e4m3x8_to_f32x8_haswell_(b_u8x16);
    __m256 b_high_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_unpackhi_epi64(b_u8x16, b_u8x16));
    __m256 diff_low_f32x8 = _mm256_sub_ps(a_low_f32x8, b_low_f32x8);
    __m256 diff_high_f32x8 = _mm256_sub_ps(a_high_f32x8, b_high_f32x8);
    first_acc_f32x8 = _mm256_fmadd_ps(diff_low_f32x8, diff_low_f32x8, first_acc_f32x8);
    second_acc_f32x8 = _mm256_fmadd_ps(diff_high_f32x8, diff_high_f32x8, second_acc_f32x8);
    if (n) goto nk_sqeuclidean_e4m3_haswell_cycle;

    *result = nk_reduce_add_f32x8_haswell_(_mm256_add_ps(first_acc_f32x8, second_acc_f32x8));
}

/** Squared Euclidean distance between two e5m2 vectors, accumulated in f32. */
NUMKONG_INLINE void nk_squared_distance_e5m2_haswell_(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                      nk_f32_t *result) {
    // E5M2 shares F16's exponent bias (15): `byte << 8` equals the matching F16 encoding.
    // `vpunpck*bw` against zero is the free widen+shift: zero byte in low half of each
    // 16-bit lane, E5M2 byte in high half. Per-128-bit-lane scrambled; commutative sum
    // reduction is invariant under that.
    __m256 first_acc_f32x8 = _mm256_setzero_ps();
    __m256 second_acc_f32x8 = _mm256_setzero_ps();
    __m128i const zero_u8x16 = _mm_setzero_si128();
    __m128i a_u8x16, b_u8x16;

nk_sqeuclidean_e5m2_haswell_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        a_u8x16 = a_vec.xmm;
        b_u8x16 = b_vec.xmm;
        n = 0;
    }
    else {
        a_u8x16 = _mm_loadu_si128((__m128i const *)a);
        b_u8x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }
    __m128i a_even_f16x8 = _mm_unpacklo_epi8(zero_u8x16, a_u8x16);
    __m128i a_odd_f16x8 = _mm_unpackhi_epi8(zero_u8x16, a_u8x16);
    __m128i b_even_f16x8 = _mm_unpacklo_epi8(zero_u8x16, b_u8x16);
    __m128i b_odd_f16x8 = _mm_unpackhi_epi8(zero_u8x16, b_u8x16);
    __m256 a_first_f32x8 = _mm256_cvtph_ps(a_even_f16x8);
    __m256 a_second_f32x8 = _mm256_cvtph_ps(a_odd_f16x8);
    __m256 b_first_f32x8 = _mm256_cvtph_ps(b_even_f16x8);
    __m256 b_second_f32x8 = _mm256_cvtph_ps(b_odd_f16x8);
    __m256 diff_first_f32x8 = _mm256_sub_ps(a_first_f32x8, b_first_f32x8);
    __m256 diff_second_f32x8 = _mm256_sub_ps(a_second_f32x8, b_second_f32x8);
    first_acc_f32x8 = _mm256_fmadd_ps(diff_first_f32x8, diff_first_f32x8, first_acc_f32x8);
    second_acc_f32x8 = _mm256_fmadd_ps(diff_second_f32x8, diff_second_f32x8, second_acc_f32x8);
    if (n) goto nk_sqeuclidean_e5m2_haswell_cycle;

    *result = nk_reduce_add_f32x8_haswell_(_mm256_add_ps(first_acc_f32x8, second_acc_f32x8));
}

#pragma endregion FP8 Floats

#if NUMKONG_TARGET_HASWELL
#if NUMKONG_FAMILY_SPATIAL

#pragma region F16 and BF16 Floats

NUMKONG_API nk_status_t nk_sqeuclidean_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f16_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f16_haswell_(a, b, n, result);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(*result)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f16_haswell(nk_f16_t const *a, nk_f16_t const *b, nk_size_t n, nk_f32_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 a_f32x8, b_f32x8;
    __m256 dot_product_f32x8 = _mm256_setzero_ps(), a_norm_sq_f32x8 = _mm256_setzero_ps(),
           b_norm_sq_f32x8 = _mm256_setzero_ps();

nk_angular_f16_haswell_cycle:
    if (n < 8) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_f16x8_to_f32x8_haswell_(a, &a_vec, n);
        nk_partial_load_f16x8_to_f32x8_haswell_(b, &b_vec, n);
        a_f32x8 = a_vec.ymm_ps;
        b_f32x8 = b_vec.ymm_ps;
        n = 0;
    }
    else {
        a_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)a));
        b_f32x8 = _mm256_cvtph_ps(_mm_loadu_si128((__m128i const *)b));
        n -= 8, a += 8, b += 8;
    }
    dot_product_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, dot_product_f32x8);
    a_norm_sq_f32x8 = _mm256_fmadd_ps(a_f32x8, a_f32x8, a_norm_sq_f32x8);
    b_norm_sq_f32x8 = _mm256_fmadd_ps(b_f32x8, b_f32x8, b_norm_sq_f32x8);
    if (n) goto nk_angular_f16_haswell_cycle;

    nk_f32_t dot_product_f32 = nk_reduce_add_f32x8_haswell_(dot_product_f32x8);
    nk_f32_t a_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(a_norm_sq_f32x8);
    nk_f32_t b_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(b_norm_sq_f32x8);
    *result = nk_angular_normalize_f32_haswell_(dot_product_f32, a_norm_sq_f32, b_norm_sq_f32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_bf16_haswell(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_bf16_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_bf16_haswell(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f32_t distance_sq;
    nk_squared_distance_bf16_haswell_(a, b, n, &distance_sq);
    *result = nk_euclidean_rescan_bf16_serial_(a, b, n, _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(distance_sq))));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_bf16_haswell(nk_bf16_t const *a, nk_bf16_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_BF16) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_bf16_t const *const a_row = a, *const b_row = b;
    nk_size_t const depth = n;
    __m256i a_bf16_i16x16, b_bf16_i16x16;
    __m256 dot_product_f32x8 = _mm256_setzero_ps(), a_norm_sq_f32x8 = _mm256_setzero_ps(),
           b_norm_sq_f32x8 = _mm256_setzero_ps();
    __m256i mask_high_u32x8 = _mm256_set1_epi32((int)0xFFFF0000);

nk_angular_bf16_haswell_cycle:
    if (n < 16) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b16x16_haswell_(a, &a_vec, n);
        nk_partial_load_b16x16_haswell_(b, &b_vec, n);
        a_bf16_i16x16 = a_vec.ymm;
        b_bf16_i16x16 = b_vec.ymm;
        n = 0;
    }
    else {
        a_bf16_i16x16 = _mm256_loadu_si256((__m256i const *)a);
        b_bf16_i16x16 = _mm256_loadu_si256((__m256i const *)b);
        n -= 16, a += 16, b += 16;
    }
    __m256 a_even_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(a_bf16_i16x16, 16));
    __m256 b_even_f32x8 = _mm256_castsi256_ps(_mm256_slli_epi32(b_bf16_i16x16, 16));
    dot_product_f32x8 = _mm256_fmadd_ps(a_even_f32x8, b_even_f32x8, dot_product_f32x8);
    a_norm_sq_f32x8 = _mm256_fmadd_ps(a_even_f32x8, a_even_f32x8, a_norm_sq_f32x8);
    b_norm_sq_f32x8 = _mm256_fmadd_ps(b_even_f32x8, b_even_f32x8, b_norm_sq_f32x8);
    __m256 a_odd_f32x8 = _mm256_castsi256_ps(_mm256_and_si256(a_bf16_i16x16, mask_high_u32x8));
    __m256 b_odd_f32x8 = _mm256_castsi256_ps(_mm256_and_si256(b_bf16_i16x16, mask_high_u32x8));
    dot_product_f32x8 = _mm256_fmadd_ps(a_odd_f32x8, b_odd_f32x8, dot_product_f32x8);
    a_norm_sq_f32x8 = _mm256_fmadd_ps(a_odd_f32x8, a_odd_f32x8, a_norm_sq_f32x8);
    b_norm_sq_f32x8 = _mm256_fmadd_ps(b_odd_f32x8, b_odd_f32x8, b_norm_sq_f32x8);
    if (n) goto nk_angular_bf16_haswell_cycle;

    nk_f32_t dot_product_f32 = nk_reduce_add_f32x8_haswell_(dot_product_f32x8);
    nk_f32_t a_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(a_norm_sq_f32x8);
    nk_f32_t b_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(b_norm_sq_f32x8);
    *result = nk_angular_rescan_bf16_serial_(
        a_row, b_row, depth, a_norm_sq_f32, b_norm_sq_f32,
        nk_angular_normalize_f32_haswell_(dot_product_f32, a_norm_sq_f32, b_norm_sq_f32));
    return nk_success_k;
}

#pragma endregion F16 and BF16 Floats

#pragma region I8 and U8 Integers

NUMKONG_API nk_status_t nk_sqeuclidean_i8_haswell(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_u32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_i8_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_i8_haswell(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq_u32;
    nk_squared_distance_i8_haswell_(a, b, n, &distance_sq_u32);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss((nk_f32_t)distance_sq_u32)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_i8_haswell(nk_i8_t const *a, nk_i8_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_I8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    __m256i dot_product_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_sq_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_sq_i32x8 = _mm256_setzero_si256();

    // AVX2 has no instructions for 8-bit signed integer dot products,
    // but it has a weird instruction for mixed signed-unsigned 8-bit dot product.
    // So we need to normalize the first vector to its absolute value,
    // and shift the product sign into the second vector.
    //
    //      __m256i a_i8_abs_vec = _mm256_abs_epi8(a_i8_vec);
    //      __m256i b_i8_flipped_vec = _mm256_sign_epi8(b_i8_vec, a_i8_vec);
    //      __m256i ab_i16_vec = _mm256_maddubs_epi16(a_i8_abs_vec, b_i8_flipped_vec);
    //
    // The problem with this approach, however, is the `-128` value in the second vector.
    // Flipping its sign will do nothing, and the result will be incorrect.
    // This can easily lead to noticeable numerical errors in the final result.
    __m128i a_i8x16, b_i8x16;

nk_angular_i8_haswell_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        a_i8x16 = a_vec.xmm;
        b_i8x16 = b_vec.xmm;
        n = 0;
    }
    else {
        a_i8x16 = _mm_loadu_si128((__m128i const *)a);
        b_i8x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }

    // Sign extend i8 → i16 directly (128-bit → 256-bit, no port 5 pressure)
    __m256i a_i16x16 = _mm256_cvtepi8_epi16(a_i8x16);
    __m256i b_i16x16 = _mm256_cvtepi8_epi16(b_i8x16);

    // Multiply and accumulate as i16 pairs, accumulate products as i32:
    dot_product_i32x8 = _mm256_add_epi32(dot_product_i32x8, _mm256_madd_epi16(a_i16x16, b_i16x16));
    a_norm_sq_i32x8 = _mm256_add_epi32(a_norm_sq_i32x8, _mm256_madd_epi16(a_i16x16, a_i16x16));
    b_norm_sq_i32x8 = _mm256_add_epi32(b_norm_sq_i32x8, _mm256_madd_epi16(b_i16x16, b_i16x16));

    if (n) goto nk_angular_i8_haswell_cycle;

    // Reduce to scalar
    nk_i32_t dot_product_i32 = nk_reduce_add_i32x8_haswell_(dot_product_i32x8);
    nk_u32_t a_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(a_norm_sq_i32x8);
    nk_u32_t b_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(b_norm_sq_i32x8);

    *result = nk_angular_normalize_f32_haswell_((nk_f32_t)dot_product_i32, (nk_f32_t)a_norm_sq_u32,
                                                (nk_f32_t)b_norm_sq_u32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_u8_haswell(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_u32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_u8_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_u8_haswell(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_u32_t distance_sq_u32;
    nk_squared_distance_u8_haswell_(a, b, n, &distance_sq_u32);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss((nk_f32_t)distance_sq_u32)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_u8_haswell(nk_u8_t const *a, nk_u8_t const *b, nk_size_t n, nk_f32_t *result,
                                              nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U8) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;

    __m256i dot_product_low_i32x8 = _mm256_setzero_si256();
    __m256i dot_product_high_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_sq_low_i32x8 = _mm256_setzero_si256();
    __m256i a_norm_sq_high_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_sq_low_i32x8 = _mm256_setzero_si256();
    __m256i b_norm_sq_high_i32x8 = _mm256_setzero_si256();
    __m256i const zeros_i8x32 = _mm256_setzero_si256();

    // AVX2 has no instructions for 8-bit signed integer dot products,
    // but it has a weird instruction for mixed signed-unsigned 8-bit dot product.
    // So we need to normalize the first vector to its absolute value,
    // and shift the product sign into the second vector.
    //
    //      __m256i a_i8_abs_vec = _mm256_abs_epi8(a_i8_vec);
    //      __m256i b_i8_flipped_vec = _mm256_sign_epi8(b_i8_vec, a_i8_vec);
    //      __m256i ab_i16_vec = _mm256_maddubs_epi16(a_i8_abs_vec, b_i8_flipped_vec);
    //
    // The problem with this approach, however, is the `-128` value in the second vector.
    // Flipping its sign will do nothing, and the result will be incorrect.
    // This can easily lead to noticeable numerical errors in the final result.
    __m256i a_u8x32, b_u8x32;

nk_angular_u8_haswell_cycle:
    if (n < 32) {
        nk_b256_vec_t a_vec, b_vec;
        nk_partial_load_b8x32_haswell_(a, &a_vec, n);
        nk_partial_load_b8x32_haswell_(b, &b_vec, n);
        a_u8x32 = a_vec.ymm;
        b_u8x32 = b_vec.ymm;
        n = 0;
    }
    else {
        a_u8x32 = _mm256_loadu_si256((__m256i const *)a);
        b_u8x32 = _mm256_loadu_si256((__m256i const *)b);
        a += 32, b += 32, n -= 32;
    }

    // Upcast `uint8` to `int16`. Unlike the signed version, we can use the unpacking
    // instructions instead of extracts, as they are much faster and more efficient.
    __m256i a_low_i16x16 = _mm256_unpacklo_epi8(a_u8x32, zeros_i8x32);
    __m256i a_high_i16x16 = _mm256_unpackhi_epi8(a_u8x32, zeros_i8x32);
    __m256i b_low_i16x16 = _mm256_unpacklo_epi8(b_u8x32, zeros_i8x32);
    __m256i b_high_i16x16 = _mm256_unpackhi_epi8(b_u8x32, zeros_i8x32);

    // Multiply and accumulate as `int16`, accumulate products as `int32`
    dot_product_low_i32x8 = _mm256_add_epi32(dot_product_low_i32x8, _mm256_madd_epi16(a_low_i16x16, b_low_i16x16));
    dot_product_high_i32x8 = _mm256_add_epi32(dot_product_high_i32x8, _mm256_madd_epi16(a_high_i16x16, b_high_i16x16));
    a_norm_sq_low_i32x8 = _mm256_add_epi32(a_norm_sq_low_i32x8, _mm256_madd_epi16(a_low_i16x16, a_low_i16x16));
    a_norm_sq_high_i32x8 = _mm256_add_epi32(a_norm_sq_high_i32x8, _mm256_madd_epi16(a_high_i16x16, a_high_i16x16));
    b_norm_sq_low_i32x8 = _mm256_add_epi32(b_norm_sq_low_i32x8, _mm256_madd_epi16(b_low_i16x16, b_low_i16x16));
    b_norm_sq_high_i32x8 = _mm256_add_epi32(b_norm_sq_high_i32x8, _mm256_madd_epi16(b_high_i16x16, b_high_i16x16));

    if (n) goto nk_angular_u8_haswell_cycle;

    // Further reduce to a single sum for each vector
    nk_u32_t dot_product_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(
        _mm256_add_epi32(dot_product_low_i32x8, dot_product_high_i32x8));
    nk_u32_t a_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(
        _mm256_add_epi32(a_norm_sq_low_i32x8, a_norm_sq_high_i32x8));
    nk_u32_t b_norm_sq_u32 = (nk_u32_t)nk_reduce_add_i32x8_haswell_(
        _mm256_add_epi32(b_norm_sq_low_i32x8, b_norm_sq_high_i32x8));

    *result = nk_angular_normalize_f32_haswell_((nk_f32_t)dot_product_u32, (nk_f32_t)a_norm_sq_u32,
                                                (nk_f32_t)b_norm_sq_u32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_u1_haswell(nk_u1x8_t const *a, nk_u1x8_t const *b, nk_size_t n,
                                                  nk_u32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_U1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_size_t n_bytes = n / NUMKONG_BITS_PER_BYTE;
    nk_u64_t differences = 0;
    nk_b256_vec_t a_vec, b_vec, differing_vec;

nk_sqeuclidean_u1_haswell_cycle:
    if (n_bytes < 32) {
        nk_partial_load_b8x32_haswell_(a, &a_vec, n_bytes);
        nk_partial_load_b8x32_haswell_(b, &b_vec, n_bytes);
        n_bytes = 0;
    }
    else {
        nk_load_b256_haswell_(a, &a_vec);
        nk_load_b256_haswell_(b, &b_vec);
        a += 32, b += 32, n_bytes -= 32;
    }
    differing_vec.ymm = _mm256_xor_si256(a_vec.ymm, b_vec.ymm);
    differences += _mm_popcnt_u64(differing_vec.u64s[0]) + _mm_popcnt_u64(differing_vec.u64s[1]) +
                   _mm_popcnt_u64(differing_vec.u64s[2]) + _mm_popcnt_u64(differing_vec.u64s[3]);
    if (n_bytes) goto nk_sqeuclidean_u1_haswell_cycle;

    *result = (nk_u32_t)differences;
    return nk_success_k;
}

#pragma endregion I8 and U8 Integers

#pragma region F32 and F64 Floats

NUMKONG_API nk_status_t nk_sqeuclidean_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Upcast to f64 for higher precision accumulation
    __m256d sum_f64x4 = _mm256_setzero_pd();
    __m128 a_f32x4, b_f32x4;

nk_sqeuclidean_f32_haswell_cycle:
    if (n < 4) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b32x4_haswell_(a, &a_vec, n);
        nk_partial_load_b32x4_haswell_(b, &b_vec, n);
        a_f32x4 = a_vec.xmm_ps;
        b_f32x4 = b_vec.xmm_ps;
        n = 0;
    }
    else {
        a_f32x4 = _mm_loadu_ps(a);
        b_f32x4 = _mm_loadu_ps(b);
        a += 4, b += 4, n -= 4;
    }
    __m256d a_f64x4 = _mm256_cvtps_pd(a_f32x4);
    __m256d b_f64x4 = _mm256_cvtps_pd(b_f32x4);
    __m256d diff_f64x4 = _mm256_sub_pd(a_f64x4, b_f64x4);
    sum_f64x4 = _mm256_fmadd_pd(diff_f64x4, diff_f64x4, sum_f64x4);
    if (n) goto nk_sqeuclidean_f32_haswell_cycle;

    nk_f64_t sum_f64 = nk_reduce_add_f64x4_haswell_(sum_f64x4);

    *result = sum_f64;
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Upcast to f64 for higher precision accumulation, use f64 sqrt before downcasting
    __m256d sum_f64x4 = _mm256_setzero_pd();
    __m128 a_f32x4, b_f32x4;

nk_euclidean_f32_haswell_cycle:
    if (n < 4) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b32x4_haswell_(a, &a_vec, n);
        nk_partial_load_b32x4_haswell_(b, &b_vec, n);
        a_f32x4 = a_vec.xmm_ps;
        b_f32x4 = b_vec.xmm_ps;
        n = 0;
    }
    else {
        a_f32x4 = _mm_loadu_ps(a);
        b_f32x4 = _mm_loadu_ps(b);
        a += 4, b += 4, n -= 4;
    }
    __m256d a_f64x4 = _mm256_cvtps_pd(a_f32x4);
    __m256d b_f64x4 = _mm256_cvtps_pd(b_f32x4);
    __m256d diff_f64x4 = _mm256_sub_pd(a_f64x4, b_f64x4);
    sum_f64x4 = _mm256_fmadd_pd(diff_f64x4, diff_f64x4, sum_f64x4);
    if (n) goto nk_euclidean_f32_haswell_cycle;

    nk_f64_t sum_f64 = nk_reduce_add_f64x4_haswell_(sum_f64x4);

    *result = _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(sum_f64)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f32_haswell(nk_f32_t const *a, nk_f32_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F32) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    // Upcast to f64 for higher precision accumulation
    __m256d dot_f64x4 = _mm256_setzero_pd();
    __m256d a_norm_sq_f64x4 = _mm256_setzero_pd();
    __m256d b_norm_sq_f64x4 = _mm256_setzero_pd();
    __m128 a_f32x4, b_f32x4;

nk_angular_f32_haswell_cycle:
    if (n < 4) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b32x4_haswell_(a, &a_vec, n);
        nk_partial_load_b32x4_haswell_(b, &b_vec, n);
        a_f32x4 = a_vec.xmm_ps;
        b_f32x4 = b_vec.xmm_ps;
        n = 0;
    }
    else {
        a_f32x4 = _mm_loadu_ps(a);
        b_f32x4 = _mm_loadu_ps(b);
        a += 4, b += 4, n -= 4;
    }
    __m256d a_f64x4 = _mm256_cvtps_pd(a_f32x4);
    __m256d b_f64x4 = _mm256_cvtps_pd(b_f32x4);
    dot_f64x4 = _mm256_fmadd_pd(a_f64x4, b_f64x4, dot_f64x4);
    a_norm_sq_f64x4 = _mm256_fmadd_pd(a_f64x4, a_f64x4, a_norm_sq_f64x4);
    b_norm_sq_f64x4 = _mm256_fmadd_pd(b_f64x4, b_f64x4, b_norm_sq_f64x4);
    if (n) goto nk_angular_f32_haswell_cycle;

    nk_f64_t dot_f64 = nk_reduce_add_f64x4_haswell_(dot_f64x4);
    nk_f64_t a_norm_sq_f64 = nk_reduce_add_f64x4_haswell_(a_norm_sq_f64x4);
    nk_f64_t b_norm_sq_f64 = nk_reduce_add_f64x4_haswell_(b_norm_sq_f64x4);
    *result = nk_angular_normalize_f64_haswell_(dot_f64, a_norm_sq_f64, b_norm_sq_f64);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                   nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_f64_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                                 nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_f64_t distance_sq;
    nk_squared_distance_f64_haswell_(a, b, n, &distance_sq);
    *result = nk_euclidean_rescan_f64_serial_(a, b, n, _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(distance_sq))));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_f64_haswell(nk_f64_t const *a, nk_f64_t const *b, nk_size_t n, nk_f64_t *result,
                                               nk_stream_t stream) {
    if (!NUMKONG_DTYPE_F64) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256d dot_sum_f64x4 = _mm256_setzero_pd(), dot_compensation_f64x4 = _mm256_setzero_pd();
    __m256d a_norm_sq_f64x4 = _mm256_setzero_pd(), a_compensation_f64x4 = _mm256_setzero_pd();
    __m256d b_norm_sq_f64x4 = _mm256_setzero_pd(), b_compensation_f64x4 = _mm256_setzero_pd();
    __m256d a_f64x4, b_f64x4;

nk_angular_f64_haswell_cycle:
    if (n < 4) {
        nk_b256_vec_t a_tail, b_tail;
        nk_partial_load_b64x4_haswell_(a, &a_tail, n);
        nk_partial_load_b64x4_haswell_(b, &b_tail, n);
        a_f64x4 = a_tail.ymm_pd;
        b_f64x4 = b_tail.ymm_pd;
        n = 0;
    }
    else {
        a_f64x4 = _mm256_loadu_pd(a);
        b_f64x4 = _mm256_loadu_pd(b);
        a += 4, b += 4, n -= 4;
    }
    nk_dot2_f64x4_haswell_(&dot_sum_f64x4, &dot_compensation_f64x4, a_f64x4, b_f64x4);
    nk_dot2_f64x4_haswell_(&a_norm_sq_f64x4, &a_compensation_f64x4, a_f64x4, a_f64x4);
    nk_dot2_f64x4_haswell_(&b_norm_sq_f64x4, &b_compensation_f64x4, b_f64x4, b_f64x4);
    if (n) goto nk_angular_f64_haswell_cycle;

    *result = nk_angular_normalize_f64_haswell_( //
        nk_dot_stable_sum_f64x4_haswell_(dot_sum_f64x4, dot_compensation_f64x4),
        nk_dot_stable_sum_f64x4_haswell_(a_norm_sq_f64x4, a_compensation_f64x4),
        nk_dot_stable_sum_f64x4_haswell_(b_norm_sq_f64x4, b_compensation_f64x4));
    return nk_success_k;
}

#pragma endregion F32 and F64 Floats

#pragma region FP8 Floats

NUMKONG_API nk_status_t nk_sqeuclidean_e2m3_haswell(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e2m3_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e2m3_haswell(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e2m3_haswell_(a, b, n, result);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(*result)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e2m3_haswell(nk_e2m3_t const *a, nk_e2m3_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 dot_product_f32x8 = _mm256_setzero_ps();
    __m256 a_norm_sq_f32x8 = _mm256_setzero_ps();
    __m256 b_norm_sq_f32x8 = _mm256_setzero_ps();

nk_angular_e2m3_haswell_cycle:
    if (n < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        __m256 a_f32x8 = nk_e2m3x8_to_f32x8_haswell_(a_vec.xmm);
        __m256 b_f32x8 = nk_e2m3x8_to_f32x8_haswell_(b_vec.xmm);
        dot_product_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, dot_product_f32x8);
        a_norm_sq_f32x8 = _mm256_fmadd_ps(a_f32x8, a_f32x8, a_norm_sq_f32x8);
        b_norm_sq_f32x8 = _mm256_fmadd_ps(b_f32x8, b_f32x8, b_norm_sq_f32x8);
    }
    else {
        __m256 a_f32x8 = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)a));
        __m256 b_f32x8 = nk_e2m3x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)b));
        dot_product_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, dot_product_f32x8);
        a_norm_sq_f32x8 = _mm256_fmadd_ps(a_f32x8, a_f32x8, a_norm_sq_f32x8);
        b_norm_sq_f32x8 = _mm256_fmadd_ps(b_f32x8, b_f32x8, b_norm_sq_f32x8);
        n -= 8, a += 8, b += 8;
        goto nk_angular_e2m3_haswell_cycle;
    }

    nk_f32_t dot_product_f32 = nk_reduce_add_f32x8_haswell_(dot_product_f32x8);
    nk_f32_t a_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(a_norm_sq_f32x8);
    nk_f32_t b_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(b_norm_sq_f32x8);
    *result = nk_angular_normalize_f32_haswell_(dot_product_f32, a_norm_sq_f32, b_norm_sq_f32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e3m2_haswell(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e3m2_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e3m2_haswell(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e3m2_haswell_(a, b, n, result);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(*result)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e3m2_haswell(nk_e3m2_t const *a, nk_e3m2_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 dot_product_f32x8 = _mm256_setzero_ps();
    __m256 a_norm_sq_f32x8 = _mm256_setzero_ps();
    __m256 b_norm_sq_f32x8 = _mm256_setzero_ps();

nk_angular_e3m2_haswell_cycle:
    if (n < 8) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        __m256 a_f32x8 = nk_e3m2x8_to_f32x8_haswell_(a_vec.xmm);
        __m256 b_f32x8 = nk_e3m2x8_to_f32x8_haswell_(b_vec.xmm);
        dot_product_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, dot_product_f32x8);
        a_norm_sq_f32x8 = _mm256_fmadd_ps(a_f32x8, a_f32x8, a_norm_sq_f32x8);
        b_norm_sq_f32x8 = _mm256_fmadd_ps(b_f32x8, b_f32x8, b_norm_sq_f32x8);
    }
    else {
        __m256 a_f32x8 = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)a));
        __m256 b_f32x8 = nk_e3m2x8_to_f32x8_haswell_(_mm_loadl_epi64((__m128i const *)b));
        dot_product_f32x8 = _mm256_fmadd_ps(a_f32x8, b_f32x8, dot_product_f32x8);
        a_norm_sq_f32x8 = _mm256_fmadd_ps(a_f32x8, a_f32x8, a_norm_sq_f32x8);
        b_norm_sq_f32x8 = _mm256_fmadd_ps(b_f32x8, b_f32x8, b_norm_sq_f32x8);
        n -= 8, a += 8, b += 8;
        goto nk_angular_e3m2_haswell_cycle;
    }

    nk_f32_t dot_product_f32 = nk_reduce_add_f32x8_haswell_(dot_product_f32x8);
    nk_f32_t a_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(a_norm_sq_f32x8);
    nk_f32_t b_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(b_norm_sq_f32x8);
    *result = nk_angular_normalize_f32_haswell_(dot_product_f32, a_norm_sq_f32, b_norm_sq_f32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e4m3_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e4m3_haswell_(a, b, n, result);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(*result)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e4m3_haswell(nk_e4m3_t const *a, nk_e4m3_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 dot_product_f32x8 = _mm256_setzero_ps();
    __m256 a_norm_sq_f32x8 = _mm256_setzero_ps();
    __m256 b_norm_sq_f32x8 = _mm256_setzero_ps();
    __m128i a_u8x16, b_u8x16;

nk_angular_e4m3_haswell_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        a_u8x16 = a_vec.xmm;
        b_u8x16 = b_vec.xmm;
        n = 0;
    }
    else {
        a_u8x16 = _mm_loadu_si128((__m128i const *)a);
        b_u8x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }
    __m256 a_low_f32x8 = nk_e4m3x8_to_f32x8_haswell_(a_u8x16);
    __m256 a_high_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_unpackhi_epi64(a_u8x16, a_u8x16));
    __m256 b_low_f32x8 = nk_e4m3x8_to_f32x8_haswell_(b_u8x16);
    __m256 b_high_f32x8 = nk_e4m3x8_to_f32x8_haswell_(_mm_unpackhi_epi64(b_u8x16, b_u8x16));
    dot_product_f32x8 = _mm256_fmadd_ps(a_low_f32x8, b_low_f32x8, dot_product_f32x8);
    dot_product_f32x8 = _mm256_fmadd_ps(a_high_f32x8, b_high_f32x8, dot_product_f32x8);
    a_norm_sq_f32x8 = _mm256_fmadd_ps(a_low_f32x8, a_low_f32x8, a_norm_sq_f32x8);
    a_norm_sq_f32x8 = _mm256_fmadd_ps(a_high_f32x8, a_high_f32x8, a_norm_sq_f32x8);
    b_norm_sq_f32x8 = _mm256_fmadd_ps(b_low_f32x8, b_low_f32x8, b_norm_sq_f32x8);
    b_norm_sq_f32x8 = _mm256_fmadd_ps(b_high_f32x8, b_high_f32x8, b_norm_sq_f32x8);
    if (n) goto nk_angular_e4m3_haswell_cycle;

    nk_f32_t dot_product_f32 = nk_reduce_add_f32x8_haswell_(dot_product_f32x8);
    nk_f32_t a_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(a_norm_sq_f32x8);
    nk_f32_t b_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(b_norm_sq_f32x8);
    *result = nk_angular_normalize_f32_haswell_(dot_product_f32, a_norm_sq_f32, b_norm_sq_f32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e5m2_haswell_(a, b, n, result);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                                  nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_squared_distance_e5m2_haswell_(a, b, n, result);
    *result = _mm_cvtss_f32(_mm_sqrt_ps(_mm_set_ss(*result)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_e5m2_haswell(nk_e5m2_t const *a, nk_e5m2_t const *b, nk_size_t n, nk_f32_t *result,
                                                nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256 dot_product_f32x8 = _mm256_setzero_ps();
    __m256 a_norm_sq_f32x8 = _mm256_setzero_ps();
    __m256 b_norm_sq_f32x8 = _mm256_setzero_ps();
    __m128i const zero_u8x16 = _mm_setzero_si128();
    __m128i a_u8x16, b_u8x16;

nk_angular_e5m2_haswell_cycle:
    if (n < 16) {
        nk_b128_vec_t a_vec, b_vec;
        nk_partial_load_b8x16_haswell_(a, &a_vec, n);
        nk_partial_load_b8x16_haswell_(b, &b_vec, n);
        a_u8x16 = a_vec.xmm;
        b_u8x16 = b_vec.xmm;
        n = 0;
    }
    else {
        a_u8x16 = _mm_loadu_si128((__m128i const *)a);
        b_u8x16 = _mm_loadu_si128((__m128i const *)b);
        a += 16, b += 16, n -= 16;
    }
    __m128i a_even_f16x8 = _mm_unpacklo_epi8(zero_u8x16, a_u8x16);
    __m128i a_odd_f16x8 = _mm_unpackhi_epi8(zero_u8x16, a_u8x16);
    __m128i b_even_f16x8 = _mm_unpacklo_epi8(zero_u8x16, b_u8x16);
    __m128i b_odd_f16x8 = _mm_unpackhi_epi8(zero_u8x16, b_u8x16);
    __m256 a_first_f32x8 = _mm256_cvtph_ps(a_even_f16x8);
    __m256 a_second_f32x8 = _mm256_cvtph_ps(a_odd_f16x8);
    __m256 b_first_f32x8 = _mm256_cvtph_ps(b_even_f16x8);
    __m256 b_second_f32x8 = _mm256_cvtph_ps(b_odd_f16x8);
    dot_product_f32x8 = _mm256_fmadd_ps(a_first_f32x8, b_first_f32x8, dot_product_f32x8);
    dot_product_f32x8 = _mm256_fmadd_ps(a_second_f32x8, b_second_f32x8, dot_product_f32x8);
    a_norm_sq_f32x8 = _mm256_fmadd_ps(a_first_f32x8, a_first_f32x8, a_norm_sq_f32x8);
    a_norm_sq_f32x8 = _mm256_fmadd_ps(a_second_f32x8, a_second_f32x8, a_norm_sq_f32x8);
    b_norm_sq_f32x8 = _mm256_fmadd_ps(b_first_f32x8, b_first_f32x8, b_norm_sq_f32x8);
    b_norm_sq_f32x8 = _mm256_fmadd_ps(b_second_f32x8, b_second_f32x8, b_norm_sq_f32x8);
    if (n) goto nk_angular_e5m2_haswell_cycle;

    nk_f32_t dot_product_f32 = nk_reduce_add_f32x8_haswell_(dot_product_f32x8);
    nk_f32_t a_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(a_norm_sq_f32x8);
    nk_f32_t b_norm_sq_f32 = nk_reduce_add_f32x8_haswell_(b_norm_sq_f32x8);
    *result = nk_angular_normalize_f32_haswell_(dot_product_f32, a_norm_sq_f32, b_norm_sq_f32);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_e2m1_haswell(nk_e2m1x2_t const *a, nk_e2m1x2_t const *b, nk_size_t n,
                                                    nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_E2M1) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    __m256i const lut_i8x32 = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, //
                                               0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    __m256i const nibble_mask_u8x32 = _mm256_set1_epi8(0x0F);
    __m256i sum_i32x8 = _mm256_setzero_si256();
    nk_b256_vec_t a_vec, b_vec;

nk_sqeuclidean_e2m1_haswell_cycle:
    if (n < 64) {
        nk_partial_load_b4x64_haswell_(a, &a_vec, n);
        nk_partial_load_b4x64_haswell_(b, &b_vec, n);
        n = 0;
    }
    else {
        nk_load_b256_haswell_(a, &a_vec);
        nk_load_b256_haswell_(b, &b_vec);
        a += 32, b += 32, n -= 64;
    }
    __m256i const a_high_u8x32 = _mm256_and_si256(_mm256_srli_epi16(a_vec.ymm, 4), nibble_mask_u8x32);
    __m256i const b_high_u8x32 = _mm256_and_si256(_mm256_srli_epi16(b_vec.ymm, 4), nibble_mask_u8x32);
    __m256i low_i8x32 = _mm256_sub_epi8(_mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(a_vec.ymm, nibble_mask_u8x32)),
                                        _mm256_shuffle_epi8(lut_i8x32, _mm256_and_si256(b_vec.ymm, nibble_mask_u8x32)));
    __m256i high_i8x32 = _mm256_sub_epi8(_mm256_shuffle_epi8(lut_i8x32, a_high_u8x32),
                                         _mm256_shuffle_epi8(lut_i8x32, b_high_u8x32));
    low_i8x32 = _mm256_abs_epi8(low_i8x32), high_i8x32 = _mm256_abs_epi8(high_i8x32);
    __m256i const low_i16x16 = _mm256_maddubs_epi16(low_i8x32, low_i8x32);
    __m256i const high_i16x16 = _mm256_maddubs_epi16(high_i8x32, high_i8x32);
    __m256i const squares_i32x8 = _mm256_madd_epi16(_mm256_add_epi16(low_i16x16, high_i16x16), _mm256_set1_epi16(1));
    sum_i32x8 = _mm256_add_epi32(sum_i32x8, squares_i32x8);
    if (n) goto nk_sqeuclidean_e2m1_haswell_cycle;

    // Doubled operands make every squared difference 4× too large
    *result = (nk_f32_t)(nk_u32_t)nk_reduce_add_i32x8_haswell_(sum_i32x8) * 0.25f;
    return nk_success_k;
}

#pragma endregion FP8 Floats
#endif // NUMKONG_FAMILY_SPATIAL

/** One pass over two NVFP4 rows: their dot in every lane of @p dots_vec, the first's squared norm
 *  in @p a_norm and the second's in every lane of @p b_norms_vec, each times its tensor scales. */
NUMKONG_INLINE void nk_dot_nvfp4_with_norms_haswell_(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                     nk_b128_vec_t *dots_vec, nk_f32_t *a_norm,
                                                     nk_b128_vec_t *b_norms_vec) {
    nk_dot_nvfp4x128_state_haswell_t dot_state, a_state, b_state;
    nk_dot_nvfp4x128_operand_haswell_t a_operand, b_operand;
    nk_b128_vec_t sums_vec;
    nk_dot_nvfp4x128_init_haswell(&dot_state), nk_dot_nvfp4x128_init_haswell(&a_state),
        nk_dot_nvfp4x128_init_haswell(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_haswell_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_haswell_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_haswell_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_haswell_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_nvfp4x128_update_haswell(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_haswell(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_nvfp4x128_update_haswell(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    nk_dot_nvfp4x128_finalize_haswell(&dot_state, &a_state, &b_state, &dot_state, n, &sums_vec);
    nk_f32_t const dot = nk_f32_tensor_scaled_serial_(sums_vec.f32s[0], a->tensor_scale, b->tensor_scale);
    nk_f32_t const b_norm = nk_f32_tensor_scaled_serial_(sums_vec.f32s[2], b->tensor_scale, b->tensor_scale);
    *a_norm = nk_f32_tensor_scaled_serial_(sums_vec.f32s[1], a->tensor_scale, a->tensor_scale);
    dots_vec->f32s[0] = dots_vec->f32s[1] = dots_vec->f32s[2] = dots_vec->f32s[3] = dot;
    b_norms_vec->f32s[0] = b_norms_vec->f32s[1] = b_norms_vec->f32s[2] = b_norms_vec->f32s[3] = b_norm;
}

/** The squared differences of two NVFP4 rows, subtracting before squaring, in @p squares. Returns
 *  zero when their tensor scales leave the folding window of @c nk_nvfp4_difference_factors_. */
NUMKONG_INLINE int nk_nvfp4_squared_differences_haswell_(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *squares) {
    nk_f32_t a_factor, b_factor;
    nk_nvfp4_difference_t const mode = nk_nvfp4_difference_factors_(a->tensor_scale, b->tensor_scale, &a_factor,
                                                                    &b_factor);
    if (mode == nk_nvfp4_difference_three_dot_k) return 0;
    nk_dot_nvfp4x128_operand_haswell_t a_operand, b_operand;
    __m256 squares_f32x8 = _mm256_setzero_ps();
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_nvfp4x128_haswell_(nk_nvfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_nvfp4x128_haswell_(nk_nvfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_nvfp4x128_haswell_(nk_nvfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_nvfp4x128_haswell_(nk_nvfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_nvfp4x128_differences_update_haswell(&squares_f32x8, a_operand, b_operand, a_factor, b_factor);
    }
    // Elements held at 2⁻⁷ of their values square to 2⁻¹⁴ of theirs
    nk_f32_t const sum = nk_reduce_add_f32x8_haswell_(squares_f32x8) * 16384.0f;
    *squares = mode == nk_nvfp4_difference_equal_k ? nk_f32_tensor_scaled_serial_(sum, a->tensor_scale, a->tensor_scale)
                                                   : sum;
    return mode;
}

#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_angular_nvfp4_haswell(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                 nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    nk_b128_vec_t dots_vec, b_norms_vec, results_vec;
    nk_f32_t a_norm;
    nk_dot_nvfp4_with_norms_haswell_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_angular_through_f32_from_dot_haswell_(&dots_vec, a_norm, &b_norms_vec, &results_vec);
    *result = results_vec.f32s[0];
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_nvfp4_haswell(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                   nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    // Three exact-block dots answer when certified; near-equal rows subtract first instead
    nk_b128_vec_t dots_vec, b_norms_vec;
    nk_f32_t a_norm;
    nk_dot_nvfp4_with_norms_haswell_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_f32_t const norms = a_norm + b_norms_vec.f32s[0];
    nk_f32_t squares = norms - 2 * dots_vec.f32s[0];
    if (!nk_nvfp4_three_dot_certified_(squares, norms, n)) nk_nvfp4_squared_differences_haswell_(a, b, n, &squares);
    squares = squares < 0 ? 0 : squares;
    *result = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(squares)));
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_nvfp4_haswell(nk_nvfp4_cref_t const *a, nk_nvfp4_cref_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_NVFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_nvfp4_k);
    // Three exact-block dots answer when certified; near-equal rows subtract first instead
    nk_b128_vec_t dots_vec, b_norms_vec;
    nk_f32_t a_norm;
    nk_dot_nvfp4_with_norms_haswell_(a, b, n, &dots_vec, &a_norm, &b_norms_vec);
    nk_f32_t const norms = a_norm + b_norms_vec.f32s[0];
    nk_f32_t squares = norms - 2 * dots_vec.f32s[0];
    if (!nk_nvfp4_three_dot_certified_(squares, norms, n)) nk_nvfp4_squared_differences_haswell_(a, b, n, &squares);
    squares = squares < 0 ? 0 : squares;
    *result = squares;
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

/** The angular distance from a dot and two squared norms, summed relative to powers of two. */
NUMKONG_INLINE nk_f32_t nk_angular_from_wide_f32_haswell_(nk_dot_ue8m0_state_haswell_t const *dot_state,
                                                          nk_dot_ue8m0_state_haswell_t const *a_state,
                                                          nk_dot_ue8m0_state_haswell_t const *b_state, nk_size_t n) {
    nk_b128_vec_t sums_vec, exponents_vec, dots_vec;
    nk_dot_ue8m0_finalize_haswell(dot_state, a_state, b_state, dot_state, n, &sums_vec, &exponents_vec);
    // Norm exponents are twice a code less 127, so they halve exactly
    nk_i32_t const row = exponents_vec.i32s[1] / 2, column = exponents_vec.i32s[2] / 2;
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_f32_t const column_norms[4] = {sums_vec.f32s[2], sums_vec.f32s[2], sums_vec.f32s[2], sums_vec.f32s[2]};
    dots_vec.f32s[0] = dots_vec.f32s[1] = dots_vec.f32s[2] = dots_vec.f32s[3] = sums_vec.f32s[0];
    nk_dot_f32x4_from_relative_haswell_(&dots_vec, 1, exponents_vec.i32s[0] - row - column, lanes, 0, sums_vec.f32s);
    nk_angular_f32x4_from_relative_haswell_(&dots_vec, 1, 0, lanes, sums_vec.f32s[1], column_norms);
    return dots_vec.f32s[0];
}

/** The Euclidean distance from squared differences summed relative to powers of two. */
NUMKONG_INLINE nk_f32_t nk_euclidean_from_wide_f32_haswell_(nk_dot_ue8m0_state_haswell_t const *state, nk_size_t n) {
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_ue8m0_finalize_haswell(state, state, state, state, n, &sums_vec, &exponents_vec);
    // The exponent is even, so the root halves it exactly
    sums_vec.xmm_ps = _mm_sqrt_ps(sums_vec.xmm_ps);
    nk_dot_f32x4_from_relative_haswell_(&sums_vec, 1, exponents_vec.i32s[0] / 2, lanes, 0, sums_vec.f32s);
    return sums_vec.f32s[0];
}

/** The squared Euclidean distance from the same state, without the root. */
NUMKONG_INLINE nk_f32_t nk_sqeuclidean_from_wide_f32_haswell_(nk_dot_ue8m0_state_haswell_t const *state, nk_size_t n) {
    nk_b128_vec_t sums_vec, exponents_vec;
    nk_i32_t const lanes[4] = {0, 0, 0, 0};
    nk_dot_ue8m0_finalize_haswell(state, state, state, state, n, &sums_vec, &exponents_vec);
    nk_dot_f32x4_from_relative_haswell_(&sums_vec, 1, exponents_vec.i32s[0], lanes, 0, sums_vec.f32s);
    return sums_vec.f32s[0];
}

/** Accumulates the squared differences of two rows in @p state. */
NUMKONG_INLINE void nk_mxfp4_squared_differences_haswell_(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b,
                                                          nk_size_t n, nk_dot_ue8m0_state_haswell_t *state) {
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp4x128_haswell_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp4x128_haswell_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp4x128_haswell_(nk_mxfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp4x128_haswell_(nk_mxfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_differences_update_haswell(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp4_squared_differences_haswell_ */
NUMKONG_INLINE void nk_mxfp6e2m3_squared_differences_haswell_(nk_mxfp6e2m3_cref_t const *a,
                                                              nk_mxfp6e2m3_cref_t const *b, nk_size_t n,
                                                              nk_dot_ue8m0_state_haswell_t *state) {
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_differences_update_haswell(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp4_squared_differences_haswell_ */
NUMKONG_INLINE void nk_mxfp6e3m2_squared_differences_haswell_(nk_mxfp6e3m2_cref_t const *a,
                                                              nk_mxfp6e3m2_cref_t const *b, nk_size_t n,
                                                              nk_dot_ue8m0_state_haswell_t *state) {
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_differences_update_haswell(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp4_squared_differences_haswell_ */
NUMKONG_INLINE void nk_mxfp8e4m3_squared_differences_haswell_(nk_mxfp8e4m3_cref_t const *a,
                                                              nk_mxfp8e4m3_cref_t const *b, nk_size_t n,
                                                              nk_dot_ue8m0_state_haswell_t *state) {
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_differences_update_haswell(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

/** @copydoc nk_mxfp4_squared_differences_haswell_ */
NUMKONG_INLINE void nk_mxfp8e5m2_squared_differences_haswell_(nk_mxfp8e5m2_cref_t const *a,
                                                              nk_mxfp8e5m2_cref_t const *b, nk_size_t n,
                                                              nk_dot_ue8m0_state_haswell_t *state) {
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_differences_update_haswell(state, a_operand, b_operand, dimensions, active_dimensions);
    }
}

#if NUMKONG_FAMILY_SPATIAL
NUMKONG_API nk_status_t nk_angular_mxfp4_haswell(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                 nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_haswell_t dot_state, a_state, b_state;
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(&dot_state), nk_dot_ue8m0_init_haswell(&a_state), nk_dot_ue8m0_init_haswell(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp4x128_haswell_(nk_mxfp4_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp4x128_haswell_(nk_mxfp4_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp4x128_haswell_(nk_mxfp4_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp4x128_haswell_(nk_mxfp4_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_haswell(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_haswell_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp4_haswell(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                   nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp4_squared_differences_haswell_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp4_haswell(nk_mxfp4_cref_t const *a, nk_mxfp4_cref_t const *b, nk_size_t n,
                                                     nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP4) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp4_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp4_squared_differences_haswell_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp6e2m3_haswell(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_haswell_t dot_state, a_state, b_state;
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(&dot_state), nk_dot_ue8m0_init_haswell(&a_state), nk_dot_ue8m0_init_haswell(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp6e2m3x128_haswell_(nk_mxfp6e2m3_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_haswell(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_haswell_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp6e2m3_haswell(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                       nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp6e2m3_squared_differences_haswell_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp6e2m3_haswell(nk_mxfp6e2m3_cref_t const *a, nk_mxfp6e2m3_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E2M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e2m3_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp6e2m3_squared_differences_haswell_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp6e3m2_haswell(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_ue8m0_state_haswell_t dot_state, a_state, b_state;
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(&dot_state), nk_dot_ue8m0_init_haswell(&a_state), nk_dot_ue8m0_init_haswell(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp6e3m2x128_haswell_(nk_mxfp6e3m2_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_haswell(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_haswell_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp6e3m2_haswell(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                       nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp6e3m2_squared_differences_haswell_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp6e3m2_haswell(nk_mxfp6e3m2_cref_t const *a, nk_mxfp6e3m2_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP6E3M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp6e3m2_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp6e3m2_squared_differences_haswell_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp8e4m3_haswell(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_haswell_t dot_state, a_state, b_state;
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(&dot_state), nk_dot_ue8m0_init_haswell(&a_state), nk_dot_ue8m0_init_haswell(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp8e4m3x128_haswell_(nk_mxfp8e4m3_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_haswell(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_haswell_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp8e4m3_haswell(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                       nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp8e4m3_squared_differences_haswell_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp8e4m3_haswell(nk_mxfp8e4m3_cref_t const *a, nk_mxfp8e4m3_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E4M3) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e4m3_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp8e4m3_squared_differences_haswell_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_angular_mxfp8e5m2_haswell(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                     nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_haswell_t dot_state, a_state, b_state;
    nk_dot_ue8m0_f32x128_operand_haswell_t a_operand, b_operand;
    nk_dot_ue8m0_init_haswell(&dot_state), nk_dot_ue8m0_init_haswell(&a_state), nk_dot_ue8m0_init_haswell(&b_state);
    for (nk_size_t dimensions = 0; dimensions < n; dimensions += 128) {
        nk_size_t const active_dimensions = n - dimensions < 128 ? n - dimensions : 128;
        if (active_dimensions == 128) {
            nk_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand);
            nk_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand);
        }
        else {
            nk_partial_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_at_(a, dimensions), &a_operand, active_dimensions);
            nk_partial_load_mxfp8e5m2x128_haswell_(nk_mxfp8e5m2_cref_at_(b, dimensions), &b_operand, active_dimensions);
        }
        nk_dot_ue8m0_f32x128_update_haswell(&dot_state, a_operand, b_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&a_state, a_operand, a_operand, dimensions, active_dimensions);
        nk_dot_ue8m0_f32x128_update_haswell(&b_state, b_operand, b_operand, dimensions, active_dimensions);
    }
    *result = nk_angular_from_wide_f32_haswell_(&dot_state, &a_state, &b_state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_euclidean_mxfp8e5m2_haswell(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                       nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp8e5m2_squared_differences_haswell_(a, b, n, &state);
    *result = nk_euclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}

NUMKONG_API nk_status_t nk_sqeuclidean_mxfp8e5m2_haswell(nk_mxfp8e5m2_cref_t const *a, nk_mxfp8e5m2_cref_t const *b,
                                                         nk_size_t n, nk_f32_t *result, nk_stream_t stream) {
    if (!NUMKONG_DTYPE_MXFP8E5M2) return nk_unsupported_k;
    if (stream) return nk_device_memory_mismatch_k;
    nk_assert_dims_(n, nk_mxfp8e5m2_k);
    nk_dot_ue8m0_state_haswell_t state;
    nk_mxfp8e5m2_squared_differences_haswell_(a, b, n, &state);
    *result = nk_sqeuclidean_from_wide_f32_haswell_(&state, n);
    return nk_success_k;
}
#endif // NUMKONG_FAMILY_SPATIAL

#endif // NUMKONG_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_X8664_HASWELL_
#endif // NUMKONG_ARCH_X8664_
#endif // NUMKONG_SPATIAL_HASWELL_H
